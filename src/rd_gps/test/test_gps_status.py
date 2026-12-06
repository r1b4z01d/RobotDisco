"""The GPS's state in words (rd_gps/status.py), without ROS running or a receiver."""
import json
import math

from gps_msgs.msg import GPSStatus
from rd_gps import status as S

NAN = math.nan


def test_no_receiver_no_fix_and_a_fix():
    none = S.summarize(GPSStatus.STATUS_NO_FIX, 0, 0, NAN, NAN, NAN, NAN, NAN, -1.0, NAN, None)
    assert none["receiver"] is False and none["fix"] == "none" and none["label"] == "no receiver" and none["lat"] is None
    # the driver sends without a fix too: indoors it sees a few satellites and uses none
    indoors = S.summarize(GPSStatus.STATUS_NO_FIX, 0, 3, NAN, NAN, NAN, NAN, NAN, -1.0, NAN, 0.2)
    assert indoors["receiver"] and indoors["fix"] == "none" and indoors["label"] == "no fix" and indoors["visible"] == 3
    assert indoors["lat"] is None and indoors["h_err"] is None and indoors["hdop"] is None and indoors["speed"] is None
    json.dumps(indoors, allow_nan=False)                                   # nothing JSON cannot say
    fix = S.summarize(GPSStatus.STATUS_FIX, 14, 19, 12.3456789012, -45.6789012345, 101.234, 1.234, 2.345, 0.9, 0.031, 0.1)
    assert fix["fix"] == "gps" and fix["satellites"] == 14 and fix["lat"] == 12.3456789 and fix["lon"] == -45.6789012
    assert fix["h_err"] == 1.23 and fix["v_err"] == 2.35 and fix["hdop"] == 0.9 and fix["alt"] == 101.23 and fix["speed"] == 0.03
    # messages stopped: the receiver is gone, whatever the last one said
    gone = S.summarize(GPSStatus.STATUS_FIX, 14, 19, 12.0, -45.0, 100.0, 1.0, 2.0, 0.9, 0.0, S.STALE + 0.5)
    assert gone["receiver"] is False and gone["lat"] is None and gone["age"] == S.STALE + 0.5


def test_the_kinds_of_fix():
    kinds = {GPSStatus.STATUS_FIX: "gps", GPSStatus.STATUS_SBAS_FIX: "sbas", GPSStatus.STATUS_WAAS_FIX: "sbas", GPSStatus.STATUS_DGPS_FIX: "dgps",
             GPSStatus.STATUS_GBAS_FIX: "dgps", GPSStatus.STATUS_RTK_FLOAT: "rtk_float", GPSStatus.STATUS_RTK_FIX: "rtk_fixed"}
    for status, want in kinds.items():
        assert S.summarize(status, 10, 12, 1.0, 2.0, 3.0, 0.5, 0.8, 1.0, 0.0, 0.1)["fix"] == want
    # a status that claims a fix with no position is no fix
    assert S.summarize(GPSStatus.STATUS_FIX, 0, 3, NAN, NAN, NAN, NAN, NAN, -1.0, NAN, 0.1)["fix"] == "none"
    assert S.summarize(999, 5, 5, 1.0, 2.0, 3.0, 0.5, 0.8, 1.0, 0.0, 0.1)["label"] == "no fix"
