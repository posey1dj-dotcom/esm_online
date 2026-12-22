#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂抬着笔等人的时候(real_write.py 打印「等人」),在另一个终端里回答它:

    python tools/send_action.py resume      # 就这样接着写(缺的那段不管了)
    python tools/send_action.py repair      # 换好笔 / 处理好了:把缺的那几段补上,再接着写
    python tools/send_action.py abort       # 放弃这个字,抬起离开

默认走 ROS2(/esm/action);--jsonl <out>/esm_messages.jsonl 用于不装 ROS 的空跑。"""
import argparse
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("action", choices=("resume", "repair", "abort"))
ap.add_argument("--text", default="")
ap.add_argument("--topic", default="/esm/action")
ap.add_argument("--jsonl", default=None)
a = ap.parse_args()
msg = json.dumps({"action": a.action, "source": "human", "text": a.text}, ensure_ascii=False)
if a.jsonl:
    with open(Path(a.jsonl).with_suffix(".actions.jsonl"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")
else:
    import rclpy
    from std_msgs.msg import String
    rclpy.init(); n = rclpy.create_node("esm_send_action"); pub = n.create_publisher(String, a.topic, 10)
    t0 = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t0 < 5.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    if pub.get_subscription_count() == 0:
        raise SystemExit("没有人在听 /esm/action:执行器没在跑,或者 ROS_DOMAIN_ID 不一样。没有发送。")
    pub.publish(String(data=msg)); rclpy.spin_once(n, timeout_sec=0.3); n.destroy_node(); rclpy.shutdown()
print("已发送:", msg)
