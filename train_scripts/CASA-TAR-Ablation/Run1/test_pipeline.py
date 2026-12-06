"""Scheduler guards for Run1: slot cap, external memory and the launch race.

The queue launches a job and only then does PyTorch allocate its memory, so a
second launch on the same card could overcommit and both jobs would die with
CUDA OOM. These cases pin the fit() contract that prevents it.
"""
import os
import time

os.environ.setdefault("TARAB_LOCAL_IO", "1")

import pipeline as P  # noqa: E402

BUDGET = 31583


class Process:
    def __init__(self, pid):
        self.pid = pid


def stub(free, used):
    P.free_memory = lambda gpu: free
    P.process_memory = lambda pid: used.get(pid, 0)


def item(job, reserved, pid, age=0.0):
    return dict(job=job, process=Process(pid), reserved=reserved, started=time.time() - age)


def test_nothing_starts_before_the_first_job_allocates():
    stub(16000, {})
    first = P.fit([("TAR_CG-2334", "SYSU-CD-256"), ("TAR_CG-2335", "SYSU-CD-256")],
                  {}, BUDGET, 0)
    assert first is not None and first[0] == "TAR_CG-2334"
    active = {101: item(first, 12800, 101)}
    assert P.fit([("TAR_CG-2335", "SYSU-CD-256")], active, BUDGET, 0) is None


def test_allocated_and_occupied_gpu_refuses_another_job():
    stub(7000, {101: 9000})
    active = {101: item(("TAR_CG-2334", "SYSU-CD-256"), 12800, 101)}
    assert P.fit([("TAR_CG-2335", "SYSU-CD-256")], active, BUDGET, 0) is None


def test_idle_gpu_admits_a_second_job_when_both_fit():
    stub(31000, {})
    active = {101: item(("TAR_CG-2334", "SYSU-CD-256"), 12800, 101)}
    chosen = P.fit([("TAR_DIFF-2334", "SYSU-CD-256")], active, BUDGET, 0)
    assert chosen is not None and chosen[0] == "TAR_DIFF-2334"


def test_slot_cap_holds_regardless_of_free_memory():
    stub(31000, {101: 9800, 102: 11300})
    active = {101: item(("TAR_CG-2334", "SYSU-CD-256"), 12800, 101),
              102: item(("TAR_DIFF-2334", "SYSU-CD-256"), 12400, 102)}
    assert P.fit([("TAR_CG-2335", "SYSU-CD-256")], active, BUDGET, 0) is None


def test_warming_reservation_expires():
    active = {101: item(("TAR_CG-2334", "SYSU-CD-256"), 12800, 101, age=P.STARTUP_GRACE + 1)}
    stub(22000, {101: 9800})
    assert P.warming(active) == 0
    assert P.fit([("TAR_DIFF-2334", "SYSU-CD-256")], active, BUDGET, 0) is not None
    stub(8000, {101: 9800})
    assert P.fit([("TAR_DIFF-2334", "SYSU-CD-256")], active, BUDGET, 0) is None


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"[TEST] {test.__name__} ok")
    print(f"[TESTS] {len(tests)} passed")
