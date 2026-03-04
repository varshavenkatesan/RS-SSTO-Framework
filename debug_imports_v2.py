import sys
import os
import traceback

with open("import_error.log", "w") as f:
    try:
        import sim_config
        f.write("sim_config loaded\n")
        
        import environment.environment
        f.write("environment loaded\n")
        
        import visualization.simulator
        f.write("simulator loaded\n")
        
    except Exception as e:
        traceback.print_exc(file=f)
