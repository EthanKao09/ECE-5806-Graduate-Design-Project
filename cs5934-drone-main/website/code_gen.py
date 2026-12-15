python
import logging
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.motion_commander import MotionCommander

# URI to the Crazyflie to connect to
URI = 'radio://0/80/2M/E7E7E7E7E7'

# Only output errors from the logging framework
logging.basicConfig(level=logging.ERROR)

if __name__ == '__main__':
    # Initialize the low-level drivers
    cflib.crtp.init_drivers()

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        # The MotionCommander simplifies high-level movements
        # Taking off is handled automatically upon entering the context manager
        # default_height is in meters
        with MotionCommander(scf, default_height=0.3) as mc:
            # Keep the drone in the air for 3 seconds
            time.sleep(3)
            
            # The drone will automatically land when exiting the 'with' block
