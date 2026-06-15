AVG_CAR_LENGTH_M = 4.5   # ~14.7 ft
MIN_GAP_M = 0.61         # 2 ft
CAR_SLOT_M = AVG_CAR_LENGTH_M + MIN_GAP_M  # ~5.11 m per queued car slot

STARTUP_HEADWAY_S = 2.0  # seconds between successive cars beginning to move at green

DEFAULT_GREEN_S = 30.0
DEFAULT_YELLOW_S = 4.0

MPH_TO_MPS = 0.44704
DEFAULT_SPEED_LIMIT_MPH = 25.0
DEFAULT_SPEED_LIMIT_MPS = DEFAULT_SPEED_LIMIT_MPH * MPH_TO_MPS  # 11.176 m/s

ACCELERATION = 0.18*9.81 # in m/s
TIME_TO_SPEED = DEFAULT_SPEED_LIMIT_MPS / ACCELERATION
DISTANCE_TO_SPEED = 0.5*ACCELERATION*TIME_TO_SPEED**2 # distance covered before reaching full speed

FLOWING_HEADWAY_SLOTS = 2        # front-to-front spacing at cruise = N × CAR_SLOT_M
HIGHWAY_FLOWING_HEADWAY_S = 1.5  # fixed time headway on motorways / Lake Shore Drive

