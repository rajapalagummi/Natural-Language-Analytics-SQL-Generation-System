import os
import sys
import sqlite3
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_pipeline


def fake_events(match_id):
    nan = np.nan
    return pd.DataFrame([
        {"id": "s1", "type": "Shot", "player_id": 1, "player": "A", "team": "Home", "position": "FW", "minute": 10,
         "location": [110, 40], "shot_outcome": "Goal", "shot_technique": "Normal", "shot_body_part": "Head",
         "shot_statsbomb_xg": 0.4, "under_pressure": nan},
        {"id": "s2", "type": "Shot", "player_id": 1, "player": "A", "team": "Home", "position": "FW", "minute": 20,
         "location": [100, 30], "shot_outcome": "Off T", "shot_technique": "Normal", "shot_body_part": "Right Foot",
         "shot_statsbomb_xg": 0.1, "under_pressure": True},
        {"id": "p1", "type": "Pass", "player_id": 2, "player": "B", "team": "Home", "position": "MF", "minute": 9,
         "pass_outcome": nan, "pass_goal_assist": True, "pass_shot_assist": nan, "pass_assisted_shot_id": "s1",
         "under_pressure": nan, "pass_switch": nan, "pass_through_ball": True, "pass_cross": nan},
        {"id": "p2", "type": "Pass", "player_id": 2, "player": "B", "team": "Home", "position": "MF", "minute": 19,
         "pass_outcome": nan, "pass_goal_assist": nan, "pass_shot_assist": True, "pass_assisted_shot_id": "s2",
         "under_pressure": nan, "pass_switch": nan, "pass_through_ball": nan, "pass_cross": nan},
        {"id": "p3", "type": "Pass", "player_id": 2, "player": "B", "team": "Home", "position": "MF", "minute": 30,
         "pass_outcome": "Incomplete", "pass_goal_assist": nan, "pass_shot_assist": nan, "pass_assisted_shot_id": nan,
         "under_pressure": nan, "pass_switch": nan, "pass_through_ball": nan, "pass_cross": nan},
    ])


def test_flags_assists_and_key_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(data_pipeline, "DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(data_pipeline.sb, "events", fake_events)
    data_pipeline.setup_db()
    con = sqlite3.connect(data_pipeline.DB_PATH)
    data_pipeline.process_match(con, 1, "Home", "Away", 1, 0, "2015-08-01")

    b = con.execute("SELECT assists, key_passes, passes, pass_accuracy, xa FROM player_match_stats WHERE player_name='B'").fetchone()
    assert b == (1, 2, 3, 66.67, 0.5)
    a = con.execute("SELECT goals, shots, shots_on_target, xg FROM player_match_stats WHERE player_name='A'").fetchone()
    assert a == (1, 2, 1, 0.5)
    assert con.execute("SELECT SUM(under_pressure), SUM(through_ball), SUM(switch_pass) FROM passes").fetchone() == (0, 1, 0)
    assert con.execute("SELECT SUM(under_pressure) FROM shots").fetchone() == (1,)
    assert con.execute("SELECT outcome FROM passes WHERE pass_id='p1'").fetchone() == ("Complete",)
