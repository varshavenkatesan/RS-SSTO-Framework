try:
    import sim_config
    print("sim_config loaded")
    import environment.environment
    print("environment loaded")
    import visualization.simulator
    print("simulator loaded")
except Exception as e:
    import traceback
    traceback.print_exc()
