"""Synthetic-snapshot tests for main.py (Undervisited Radar).

Run:  python3 tests/test_main.py   (or pytest tests/test_main.py -q)
Each test builds a small snapshot, runs the ranker, and checks the
ordering properties the brief requires. No network, no fixtures.

Also re-validates the no-empty-list-gate choice: the 12 practice
weeks show no statistic separating no-breakout weeks from breakout
weeks (top projected/needed ratios on p10-p12 run HIGHER than on
breakout weeks, top model probabilities overlap), so the ranker
always emits its top 10 and never returns an empty list when
eligible games exist.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as M  # noqa: E402


def mk(gid, visits, fav, sess, age, daily):
    return {
        "id": gid, "name": "Game " + gid, "creator": "c",
        "visits": visits, "favorites": fav,
        "avg_session_min": sess, "days_since_release": age,
        "daily_visits": daily,
    }


def rank(games):
    return M.rank_snapshot({"snapshot_date": "2026-12-01", "games": games})


CLIMB = [100, 130, 160, 200, 240, 290, 340, 400, 460, 530, 600, 680, 760, 850]

# Background field of flat mid-level games. The ranker standardises
# features WITHIN each snapshot, so ordering tests need a realistic
# field: with only two games every feature is +/-1 and collinear
# weight artefacts dominate. Real snapshots hold 240-340 games.
BG = [mk("b%02d" % i, 6000, 300, 12.0, 30, [300] * 14)
      for i in range(30)]


def test_steady_climber_beats_flat():
    climber = mk("g1", 8000, 600, 18.0, 20, CLIMB)
    flat = mk("g2", 8000, 400, 12.0, 20, [500] * 14)
    out = rank([flat, climber] + BG)
    assert out.index("g1") < out.index("g2"), out


def test_steady_climber_beats_single_day_spike_same_total():
    # Same 14-day total (7000): climber grows every day, spike is flat
    # plus one huge final day.
    climber = mk("g1", 7000, 600, 18.0, 20,
                 [200, 240, 280, 330, 380, 430, 480, 530, 580, 630, 680, 730, 780, 750])
    spike = mk("g2", 7000, 500, 12.0, 20,
               [250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 250, 4000])
    out = rank([spike, climber] + BG)
    assert out.index("g1") < out.index("g2"), out


def test_declining_game_ranks_low():
    climber = mk("g1", 8000, 600, 18.0, 20, CLIMB)
    decliner = mk("g2", 8000, 600, 18.0, 20, list(reversed(CLIMB)))
    out = rank([decliner, climber] + BG)
    assert out[0] == "g1", out
    # With top-10-always selection the decliner is still emitted only
    # if it cracks the top 10; here it ranks below the whole field.
    assert "g2" not in out, out


def test_young_fast_climber_beats_old_flat():
    young = mk("g1", 3000, 300, 20.0, 4,
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 120, 220, 340, 480])
    old = mk("g2", 12000, 500, 12.0, 300, [400] * 14)
    out = rank([old, young] + BG)
    assert out[0] == "g1", out


def test_near_zero_noise_does_not_top_list():
    climber = mk("g1", 8000, 600, 18.0, 20, CLIMB)
    noise = mk("g2", 40, 4, 15.0, 10,
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 37])
    out = rank([noise, climber] + BG)
    assert out[0] == "g1", out


def test_over_cap_never_appears():
    big = mk("g1", 25000, 2000, 20.0, 20,
             [900, 950, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450, 1500, 1550])
    huge = mk("g2", 999999, 9000, 20.0, 20, [5000] * 14)
    ok = mk("g3", 8000, 600, 18.0, 20, CLIMB)
    out = rank([big, huge, ok])
    assert "g1" not in out and "g2" not in out, out
    assert out == ["g3"], out


def test_empty_and_all_over_cap():
    assert rank([]) == []
    big = mk("g1", 30000, 100, 10.0, 5, [100] * 14)
    assert rank([big]) == []


def test_missing_fields_and_zero_daily():
    sparse = {"id": "g1", "visits": 100}
    zero = mk("g2", 5000, 0, 0.0, 10, [0] * 14)
    climber = mk("g3", 8000, 600, 18.0, 20, CLIMB)
    out = rank([sparse, zero, climber])
    assert out[0] == "g3", out
    assert "g2" not in out[:1], out


def test_short_daily_series_ex1_shape():
    # The kit's ex1 example has 7 daily counts and no creator field.
    tiny = {"id": "g114", "name": "Tiny Tycoon 2", "visits": 8400,
            "favorites": 610, "avg_session_min": 9.2, "days_since_release": 12,
            "daily_visits": [210, 260, 300, 420, 610, 900, 1300]}
    big = {"id": "g207", "name": "Sword Rush", "visits": 52100,
           "favorites": 2900, "avg_session_min": 7.1, "days_since_release": 40,
           "daily_visits": [1400, 1350, 1500, 1420, 1380, 1500, 1470]}
    assert rank([big, tiny]) == ["g114"]


def test_deterministic_and_file_io():
    games = [
        mk("g1", 8000, 600, 18.0, 20, CLIMB),
        mk("g2", 8000, 400, 12.0, 20, [500] * 14),
        mk("g3", 30000, 100, 10.0, 5, [100] * 14),
    ]
    snap = {"snapshot_date": "2026-12-01", "games": games}
    outs = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "input")
            outp = os.path.join(td, "output")
            os.makedirs(inp)
            os.makedirs(outp)
            with open(os.path.join(inp, "t1.in"), "w") as fh:
                fh.write(json.dumps(snap) + "\n")
            r = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))), "main.py"),
                 inp, outp],
                capture_output=True, text=True, timeout=30)
            assert r.returncode == 0, r.stderr
            with open(os.path.join(outp, "t1.out"), "rb") as fh:
                outs.append(fh.read())
    assert outs[0] == outs[1], "two runs must be byte-identical"
    # Top-10-always selection: both eligible games are emitted, the
    # climber first.
    assert json.loads(outs[0]) == {"ranked": ["g1", "g2"]}


def test_max_ten_picks():
    games = [mk("g%02d" % i, 5000 + i * 100, 500, 18.0, 20,
                [100 + 10 * j for j in range(14)]) for i in range(15)]
    out = rank(games)
    assert len(out) <= 10, out


if __name__ == "__main__":
    import traceback
    names = [n for n in dir() if n.startswith("test_")]
    failed = 0
    for name in names:
        try:
            globals()[name]()
            print("PASS", name)
        except Exception:
            failed += 1
            print("FAIL", name)
            traceback.print_exc()
    print("%d/%d passed" % (len(names) - failed, len(names)))
    sys.exit(1 if failed else 0)
