from brickagent import Assembly
from brickmagination.kit import put


def build():
    m = Assembly("duck")

    # 1. Feet and legs (orange) - front is -z (z=0), rear is +z (z=6)
    # Feet at z=2..3, ankles at z=3 (forward-pointing toes at z=2)
    put(m, "3023b", 1, 2, 0, rot=90, color="orange")  # left foot 1x2
    put(m, "3023b", 4, 2, 0, rot=90, color="orange")  # right foot 1x2
    put(m, "6141", 1, 3, 1, rot=0, color="orange")    # left ankle 1x1 round
    put(m, "6141", 4, 3, 1, rot=0, color="orange")    # right ankle 1x1 round

    # 2. Belly plate (level 2)
    put(m, "3020", 1, 2, 2, rot=0, color="yellow")    # belly 2x4 plate

    # 3. Body core & inverted slopes (level 3, h=3 -> top=6)
    put(m, "3660b", 1, 1, 3, rot=0, color="yellow")   # front left chest inverted slope
    put(m, "3660b", 3, 1, 3, rot=0, color="yellow")   # front right chest inverted slope
    put(m, "3001", 1, 3, 3, rot=0, color="yellow")    # core 2x4 brick
    put(m, "3660b", 1, 5, 3, rot=180, color="yellow") # rear left inverted slope
    put(m, "3660b", 3, 5, 3, rot=180, color="yellow") # rear right inverted slope

    # 4. Body top plate layer (level 6, h=1 -> top=7)
    put(m, "3020", 1, 1, 6, rot=0, color="yellow")    # front 2x4 plate
    put(m, "3021", 0, 3, 6, rot=90, color="yellow")   # left wing base 2x3 plate
    put(m, "3021", 4, 3, 6, rot=90, color="yellow")   # right wing base 2x3 plate
    put(m, "3022", 2, 3, 6, rot=0, color="yellow")    # center 2x2 plate
    put(m, "3023b", 2, 5, 6, rot=0, color="yellow")   # center 1x2 plate
    put(m, "3710", 1, 6, 6, rot=0, color="yellow")    # rear 1x4 plate

    # 5. Chest slopes, wings, back tiles, tail, neck (level 7+)
    # Chest cheese slopes at z=1
    put(m, "85984", 1, 1, 7, rot=0, color="yellow")
    put(m, "85984", 3, 1, 7, rot=0, color="yellow")

    # Wings: 33-deg 3x1 slopes at x=0 and x=5, z=3..5, sloping down toward tail (+z)
    put(m, "4286", 0, 3, 7, rot=180, color="yellow")
    put(m, "4286", 5, 3, 7, rot=180, color="yellow")

    # 1x3 tiles beside wings
    put(m, "63864", 1, 3, 7, rot=90, color="yellow")
    put(m, "63864", 4, 3, 7, rot=90, color="yellow")

    # 2x2 tile on back
    put(m, "3068b", 2, 4, 7, rot=0, color="yellow")

    # Tail: 1x2 plate + 1x2 cheese slope + 1x1 tiles at rear corners
    put(m, "3070b", 1, 6, 7, rot=0, color="yellow")
    put(m, "3070b", 4, 6, 7, rot=0, color="yellow")
    put(m, "3023b", 2, 6, 7, rot=0, color="yellow")
    put(m, "85984", 2, 6, 8, rot=180, color="yellow")

    # Neck: 2x2 brick
    put(m, "3003", 2, 2, 7, rot=0, color="yellow")

    # 6. Head base (level 10, h=1 -> top=11)
    put(m, "3020", 1, 1, 10, rot=0, color="yellow")   # 2x4 plate at z=1..2
    put(m, "3710", 1, 3, 10, rot=0, color="yellow")   # 1x4 plate at z=3

    # 7. Head lower layer & bill base (level 11, h=1 -> top=12)
    put(m, "3022", 2, 0, 11, rot=0, color="orange")   # bill 2x2 plate at z=0..1
    put(m, "3024", 1, 1, 11, rot=0, color="yellow")   # left cheek 1x1 plate
    put(m, "3024", 4, 1, 11, rot=0, color="yellow")   # right cheek 1x1 plate
    put(m, "3020", 1, 2, 11, rot=0, color="yellow")   # 2x4 plate behind bill

    # 8. Bill top & eye row (level 12)
    put(m, "85984", 2, 0, 12, rot=0, color="orange")  # bill 1x2 cheese slope
    put(m, "3005", 1, 1, 12, rot=0, color="black")    # left eye
    put(m, "3004", 2, 1, 12, rot=0, color="yellow")   # between eyes
    put(m, "3005", 4, 1, 12, rot=0, color="black")    # right eye
    put(m, "3001", 1, 2, 12, rot=0, color="yellow")   # back of head 2x4 brick

    # 9. Crown (level 15..19)
    put(m, "3038", 1, 1, 15, rot=270, color="yellow") # left crown 45 2x3 slope
    put(m, "3038", 3, 1, 15, rot=90, color="yellow")  # right crown 45 2x3 slope
    put(m, "26603", 2, 1, 18, rot=90, color="yellow") # crown top 2x3 tile

    return m
