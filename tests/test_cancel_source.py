#!/usr/bin/env python3
"""Source-integration assertions for native cancellation wiring.

This does not execute CUDA or prove slot reclamation. The protected TP4 gate is
required for runtime acceptance.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
engine = (root / "src/engine.cu").read_text()
main = (root / "src/main.cpp").read_text()
header = (root / "include/nc_engine.h").read_text()
failures = []


def check(name, condition):
    if not condition:
        failures.append(name)


check("request cancellation callbacks exist", "std::function<bool()> is_cancelled;" in header and "std::function<void()> on_cancel;" in header)
check("real FIFO pruning helper exists", "prune_cancelled_requests" in header)
check("admission-time recheck helper exists", "pop_next_live_request" in header)
prune = engine.find("prune_cancelled_requests(pending_queue_, cancelled_reqs)")
free_slot = engine.find("// Check if any free slot exists")
recheck = engine.find("concurrent_request_is_cancelled(pending_queue_.front())")
pop = engine.find("if (concurrent_request_is_cancelled(pending_queue_.front())) continue;")
check("FIFO pruning precedes admission recheck and free-slot check", 0 <= prune < recheck < free_slot < pop)
check("admission rejection is telemetry-counted", "admission_rechecks_.fetch_add(1" in engine and "admission_rejected_.fetch_add" in engine)
check("pending gauge follows pruning", "pending_requests_.store(static_cast<int>(pending_queue_.size())" in engine)
check("queued callbacks run after unlock", engine.find("lk.unlock();", prune) < engine.find("req.on_cancel();", prune) < engine.find("lk.lock();", prune))
check("late admission callbacks run after unlock", engine.find("for (auto& req2 : late_cancelled) if (req2.on_cancel) req2.on_cancel();") > engine.find("if (!late_cancelled.empty()) {\n                lk.unlock();"))
check("bounded cursor slicing when queue waiting or cancellable", "const bool bounded_cancel_service = queue_has_waiters || any_active_cancellable_session;" in engine and "(cnt_decoding > 0 || bounded_cancel_service) && env_prefill_cursor" in engine and "(cnt_decoding == 0 && !bounded_cancel_service) || !env_prefill_cursor" in engine)
check("scheduler boundary telemetry exists", "scheduler_boundaries_" in header and "last_boundary_steady_ns_.exchange(now_ns" in engine and "max_boundary_gap_ms_" in engine)
check("queue prune telemetry exists", "pending_prune_runs_.fetch_add" in engine and "pending_prune_removed_.fetch_add" in engine and "active_cancel_removed_.fetch_add" in engine)
check("health exposes cancellation telemetry", all(k in main for k in ["scheduler_boundaries", "last_boundary_age_ms", "max_boundary_gap_ms", "pending_prune_removed", "admission_rejected", "ipc_hup_events", "ipc_dead_marked"]))
check("epoll close counters exist", "hup_events_.fetch_add" in main and "dead_marked_.fetch_add" in main)
check("active cancellation precedes admission", engine.find("active[s]->cancelled()) {") < engine.find("// 1. Admit pending requests"))
finish_start = engine.find("auto finish_session =")
finish_end = engine.find("int prefill_rr = 0;", finish_start)
finish = engine[finish_start:finish_end]
check("canceled work drains CUDA before state release", "if (cancelled) NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));" in finish)
check("canceled generation skips completion checkpoint", "if (!cancelled && sess.prefill_done" in finish)
check("canceled session releases KV", "kv_pool_.release_slot(s);" in finish)
check("canceled session resets slot", "if (cancelled && !slot_reset) reset_slot_state(s);" in finish)
check("canceled session uses on_cancel not on_done", "if (cancelled) {\n            if (sess.req.on_cancel) sess.req.on_cancel();\n        } else if (sess.req.on_done)" in finish)
check("active and KV gauges are refreshed", "active_sessions_.store(cnt" in finish and "update_kv_gauge();" in finish)
check("token-stop paths distinguish cancellation", "finish_session(pf_slot, sess.cancelled());" in engine and "finish_session(s, sess.cancelled());" in engine)
check("async cancellation callback wired", "conn->dead.load(std::memory_order_acquire)" in main)
check("legacy cancellation callback wired", "legacy_dead->load(std::memory_order_acquire) || socket_closed(cli)" in main)
check("legacy cancel closes IPC", "creq.on_cancel = [cli]() { close(cli); };" in main)
check("RDHUP alone is not full close", "if (evf & (EPOLLERR | EPOLLHUP))" in main and "if (evf & (EPOLLERR | EPOLLHUP | EPOLLRDHUP))" not in main)

if failures:
    for name in failures:
        print(f"FAIL {name}")
    print(f"SOURCE_INTEGRATION_FAIL root={root} failures={len(failures)}")
    sys.exit(1)
print(f"SOURCE_INTEGRATION_PASS root={root} checks=24 runtime_CUDA=not-run")
