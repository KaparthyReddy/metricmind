import json
import threading

from metricmind.governance import AuditLog


def make(tmp_path, n=5):
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(n):
        log.record(action="test", i=i, user="u")
    return log


def test_chain_verifies(tmp_path):
    log = make(tmp_path)
    ok, n, problem = log.verify()
    assert ok and n == 5 and problem is None
    recs = log.read_all()
    assert [r["seq"] for r in recs] == [1, 2, 3, 4, 5]
    assert recs[0]["prev_hash"] == "0" * 64 and recs[1]["prev_hash"] == recs[0]["hash"]
    assert log.tail(2) == recs[-2:]


def test_editing_a_record_is_detected(tmp_path):
    log = make(tmp_path)
    lines = log.path.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["user"] = "someone else"
    lines[2] = json.dumps(rec)
    log.path.write_text("\n".join(lines) + "\n")
    ok, n, problem = log.verify()
    assert not ok and n == 2 and "modified" in problem


def test_deleting_a_record_is_detected(tmp_path):
    log = make(tmp_path)
    lines = log.path.read_text().splitlines()
    del lines[2]
    log.path.write_text("\n".join(lines) + "\n")
    ok, n, problem = log.verify()
    assert not ok and "removed or reordered" in problem


def test_deleting_the_last_records_leaves_a_valid_but_shorter_chain(tmp_path):
    """Truncation at the end cannot be detected by the chain alone: that is what the external sinks
    (and the seq number kept elsewhere) are for. The test documents the limit honestly."""
    log = make(tmp_path)
    lines = log.path.read_text().splitlines()[:3]
    log.path.write_text("\n".join(lines) + "\n")
    ok, n, _ = log.verify()
    assert ok and n == 3


def test_reordering_is_detected(tmp_path):
    log = make(tmp_path)
    lines = log.path.read_text().splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    log.path.write_text("\n".join(lines) + "\n")
    assert not log.verify()[0]


def test_garbage_is_detected(tmp_path):
    log = make(tmp_path, 2)
    with open(log.path, "a") as f:
        f.write("this is not json\n")
    ok, _, problem = log.verify()
    assert not ok and "JSON" in problem


def test_reopening_continues_the_chain(tmp_path):
    make(tmp_path, 3)
    again = AuditLog(tmp_path / "audit.jsonl")
    rec = again.record(action="later")
    assert rec["seq"] == 4
    assert again.verify() == (True, 4, None)


def test_concurrent_writers_keep_the_chain_intact(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")

    def work(k):
        for i in range(25):
            log.record(action="t", worker=k, i=i)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok, n, problem = log.verify()
    assert ok and n == 200 and problem is None
    assert sorted(r["seq"] for r in log.read_all()) == list(range(1, 201))


def test_sinks_receive_records_and_cannot_break_requests(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    got = []
    log.add_sink(got.append)
    log.add_sink(lambda r: 1 / 0)
    rec = log.record(action="x")
    assert got == [rec]
    assert log.verify()[0]
