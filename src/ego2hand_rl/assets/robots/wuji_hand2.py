"""Right Wuji Hand 2 hardware names from the standalone MJCF."""

SOURCE = "https://github.com/wuji-technology/wuji-description"
REVISION = "829c9aa27cb12c3a49d5b8d63c9869dd8f656702"
MODEL_PATH = "hand2/hand2_2/body/mjcf/right.xml"
MODEL_SHA256 = "2d3abb4ccdf33ba7e86c09904607971f764691f8e32657894df48a276719c7bc"
MOUNT = "r_mount"
PALM = "r_wrist"
FINGER_JOINTS = (
    "r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip",
    "r_index_finger_mcp_flex", "r_index_finger_mcp_abd", "r_index_finger_pip", "r_index_finger_dip",
    "r_middle_finger_mcp_flex", "r_middle_finger_mcp_abd", "r_middle_finger_pip", "r_middle_finger_dip",
    "r_ring_finger_mcp_flex", "r_ring_finger_mcp_abd", "r_ring_finger_pip", "r_ring_finger_dip",
    "r_pinky_mcp_flex", "r_pinky_mcp_abd", "r_pinky_pip", "r_pinky_dip",
)

# Cage pose in the joint order above. The abduction axes are those of the standalone hand.
HOME = (
    0.80, -0.30, 0.50, 0.40,
    0.45, -0.15, 0.80, 0.50,
    0.45, 0.00, 0.90, 0.30,
    0.60, 0.15, 1.10, 0.20,
    1.20, 0.20, 0.80, 0.40,
)
