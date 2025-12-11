import datetime
import json
import time

class Logger:
    def __init__(self):
        self.log_file = "surveillance_log.json"
        self.performance_log = "performance_metrics.json"
        self.start_time = time.time()

    def log_events(self, objects, actions, frame_time=None):
        log_entry = {
            "timestamp": str(datetime.datetime.now()),
            "objects": objects,
            "actions": actions,
            "performance": {
                "frame_time": frame_time,
                "fps": 1/frame_time if frame_time else None,
                "uptime": time.time() - self.start_time
            }
        }
        
        with open(self.log_file, "a") as f:
            json.dump(log_entry, f)
            f.write("\n") 