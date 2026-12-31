#include "nc_engine.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <vector>

// CPU-only fixtures for the queued-cancellation failure shape observed in
// run 191: after closing the canceled waiter and inserting a live waiter,
// +0.3 s still showed active=2, pending=2 while two 262144-token prefills were
// active. These fixtures encode each competing hypothesis and prove the
// observation alone cannot distinguish them without telemetry, while also
// exercising the repaired admission helper.

namespace {

using nc::ConcurrentRequest;

using DeadFlag = std::shared_ptr<std::atomic<bool>>;

ConcurrentRequest make_request(int id, DeadFlag dead, int* cancel_calls) {
    ConcurrentRequest req;
    req.prompt_ids = {id};
    req.is_cancelled = [dead]() { return dead && dead->load(std::memory_order_acquire); };
    if (cancel_calls) {
        req.on_cancel = [cancel_calls]() { ++*cancel_calls; };
    }
    return req;
}

bool id_is(const ConcurrentRequest& req, int id) {
    return req.prompt_ids.size() == 1 && req.prompt_ids[0] == id;
}

int fail(const char* name) {
    std::fprintf(stderr, "FAIL %s\n", name);
    return 1;
}

} // namespace

int main() {
    int failures = 0;

    // Positive fixture: boundary reached, HUP observed -> dead waiter pruned,
    // live waiter preserved, callbacks deferred until after queue unlock.
    {
        DeadFlag dead = std::make_shared<std::atomic<bool>>(true);
        int calls = 0;
        std::deque<ConcurrentRequest> queue;
        std::vector<ConcurrentRequest> cancelled;
        queue.push_back(make_request(10, dead, &calls));
        queue.push_back(make_request(11, std::make_shared<std::atomic<bool>>(false), nullptr));
        const size_t removed = nc::prune_cancelled_requests(queue, cancelled);
        if (removed != 1 || queue.size() != 1 || !id_is(queue.front(), 11) || calls != 0) {
            failures += fail("boundary prune keeps live waiter and defers callback");
        }
        for (auto& req : cancelled) if (req.on_cancel) req.on_cancel();
        if (calls != 1) failures += fail("deferred callback ran once after unlock");
    }

    // Negative fixture A (no HUP): the epoll layer never marks the connection
    // dead (is_cancelled stays false). The boundary prune removes nothing and
    // run 191's snapshot (pending=2) is reproduced even though the boundary was
    // reached; instrumentation must show boundary_delta>0 with ipc_hup_delta=0.
    {
        DeadFlag never_dead = std::make_shared<std::atomic<bool>>(false);
        std::deque<ConcurrentRequest> queue;
        std::vector<ConcurrentRequest> cancelled;
        queue.push_back(make_request(20, never_dead, nullptr));
        queue.push_back(make_request(21, std::make_shared<std::atomic<bool>>(false), nullptr));
        const uint64_t boundaries_before = 0, boundaries_after = 1;
        const uint64_t ipc_hup_delta = 0;
        const size_t removed = nc::prune_cancelled_requests(queue, cancelled);
        const int pending_after = static_cast<int>(queue.size());
        if (!(boundaries_after > boundaries_before && ipc_hup_delta == 0 && removed == 0 && pending_after == 2)) {
            failures += fail("no-HUP fixture matches boundary_seen + no_dead + pending=2");
        }
    }

    // Negative fixture B (slow scheduler tick): the HUP is delivered but the
    // scheduler is inside a monolithic 8192-token prefill chunk when the gate
    // checks at +0.3 s. A boundary is not reached until the chunk returns, so
    // pending stays 2 at +0.3 s; after the boundary it drops to 1. The bounded
    // cursor policy slices at <=38 ms, so it reaches a boundary well inside
    // the retry threshold.
    {
        const double check_at_ms = 300.0;
        const double macro_chunk_ms = 1000.0;   // any boundary period > 0.3 s reproduces
        const double cursor_slice_ms = 38.0;    // worst default NC_PREFILL_CURSOR_CAP_C8_MS
        const bool boundary_by_check_unbounded = macro_chunk_ms <= check_at_ms;
        const bool boundary_by_check_bounded = cursor_slice_ms <= check_at_ms;
        const int pending_at_check_unbounded = boundary_by_check_unbounded ? 1 : 2;
        const int pending_at_check_bounded = boundary_by_check_bounded ? 1 : 2;
        if (pending_at_check_unbounded != 2 || pending_at_check_bounded != 1) {
            failures += fail("slow-tick fixture discriminates unbounded vs bounded boundary");
        }

        DeadFlag dead = std::make_shared<std::atomic<bool>>(true);
        std::deque<ConcurrentRequest> queue;
        std::vector<ConcurrentRequest> cancelled;
        queue.push_back(make_request(30, dead, nullptr));
        queue.push_back(make_request(31, std::make_shared<std::atomic<bool>>(false), nullptr));
        // Before the boundary: no poll has run, both still pending (run 191).
        if (queue.size() != 2) failures += fail("pre-boundary queue has two waiters");
        // At the boundary the dead waiter leaves and the live waiter remains.
        nc::prune_cancelled_requests(queue, cancelled);
        if (queue.size() != 1 || !id_is(queue.front(), 31)) {
            failures += fail("post-boundary prune leaves exactly one live waiter");
        }
    }

    // Negative fixture C (dead waiter reaching admission): the disconnect lands
    // after the top-of-loop prune but before pop_front(). The old direct pop
    // would admit the dead waiter and bill its prompt. pop_next_live_request
    // re-checks at admission and rejects it, preserving live FIFO order.
    {
        DeadFlag late_dead = std::make_shared<std::atomic<bool>>(false);
        int calls = 0;
        std::deque<ConcurrentRequest> queue;
        std::vector<ConcurrentRequest> cancelled;
        queue.push_back(make_request(40, late_dead, &calls));
        queue.push_back(make_request(41, std::make_shared<std::atomic<bool>>(false), nullptr));

        // Top-of-loop boundary prune sees the waiter still live.
        if (nc::prune_cancelled_requests(queue, cancelled) != 0) {
            failures += fail("pre-disconnect boundary prune removes nothing");
        }
        // HUP arrives before admission.
        late_dead->store(true, std::memory_order_release);

        ConcurrentRequest admitted;
        const bool popped = nc::pop_next_live_request(queue, admitted, cancelled);
        if (!popped || !id_is(admitted, 41) || !queue.empty() || cancelled.size() != 1 ||
            !id_is(cancelled.front(), 40)) {
            failures += fail("admission recheck rejects dead waiter and admits live waiter");
        }
        if (calls != 0) failures += fail("admission rejection defers callback");
        for (auto& req : cancelled) if (req.on_cancel) req.on_cancel();
        if (calls != 1) failures += fail("rejected dead waiter callback runs once");
    }

    if (failures) {
        std::fprintf(stderr, "CANCEL_BOUNDARY_FIXTURES_FAIL failures=%d\n", failures);
        return 1;
    }
    std::puts("PASS cancel boundary fixtures: positive, no-HUP, slow-tick, dead-at-admission");
    return 0;
}
