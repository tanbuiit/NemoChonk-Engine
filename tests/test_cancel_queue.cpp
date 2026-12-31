#include "nc_engine.h"

#include <cstdio>
#include <deque>
#include <vector>

namespace {

nc::ConcurrentRequest request(int id, bool cancelled, int* cancel_calls) {
    nc::ConcurrentRequest req;
    req.prompt_ids = {id};
    req.is_cancelled = [cancelled]() { return cancelled; };
    if (cancel_calls) {
        req.on_cancel = [cancel_calls]() { ++*cancel_calls; };
    }
    return req;
}

bool id_is(const nc::ConcurrentRequest& req, int id) {
    return req.prompt_ids.size() == 1 && req.prompt_ids[0] == id;
}

} // namespace

int main() {
    std::deque<nc::ConcurrentRequest> queue;
    std::vector<nc::ConcurrentRequest> cancelled;
    int cancel_calls = 0;
    queue.push_back(request(1, false, nullptr));
    queue.push_back(request(2, true, &cancel_calls));
    queue.push_back(request(3, false, nullptr));
    queue.push_back(request(4, true, &cancel_calls));

    const size_t removed = nc::prune_cancelled_requests(queue, cancelled);
    if (removed != 2 || queue.size() != 2 || cancelled.size() != 2) {
        std::fprintf(stderr, "FAIL prune counts removed=%zu live=%zu cancelled=%zu\n",
                     removed, queue.size(), cancelled.size());
        return 1;
    }
    if (!id_is(queue[0], 1) || !id_is(queue[1], 3) ||
        !id_is(cancelled[0], 2) || !id_is(cancelled[1], 4)) {
        std::fprintf(stderr, "FAIL FIFO order or cancellation selection changed\n");
        return 1;
    }
    if (cancel_calls != 0) {
        std::fprintf(stderr, "FAIL callbacks ran inside the queue-lock helper\n");
        return 1;
    }
    for (auto& req : cancelled) {
        if (req.on_cancel) req.on_cancel();
    }
    if (cancel_calls != 2) {
        std::fprintf(stderr, "FAIL deferred callbacks count=%d\n", cancel_calls);
        return 1;
    }

    // An empty cancellation callback means a live request, preserving all
    // existing embedders that do not opt into disconnect polling.
    nc::ConcurrentRequest legacy;
    legacy.prompt_ids = {5};
    queue.push_back(std::move(legacy));
    cancelled.clear();
    if (nc::prune_cancelled_requests(queue, cancelled) != 0 || queue.size() != 3) {
        std::fprintf(stderr, "FAIL request without callback was not preserved\n");
        return 1;
    }

    std::puts("PASS queued cancellation prunes before admission and preserves live FIFO order");
    return 0;
}
