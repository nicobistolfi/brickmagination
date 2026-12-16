from brickagent import Assembly
from brickmagination.kit import put, footprint


def rot_for(part, want_w, want_d):
    for r in (0, 90):
        if footprint(part, r) == (want_w, want_d):
            return r
    raise ValueError(f"Cannot orient {part} to ({want_w}, {want_d})")


def build():
    m = Assembly("small_castle")

    # 1. Baseplate (8x8 green)
    put(m, "41539", 0, 0, 0, color="green")

    # 2. Courtyard paving (centered 2x2 dark bluish gray tile)
    put(m, "3068b", 3, 3, 1, color="dark bluish gray")

    # 3. Four corner towers (2x2 round cylinders with square crenellated caps)
    towers = [
        # (x, z, [(merlon_dx, merlon_dz), ...])
        (0, 0, [(0, 0), (1, 1)]),  # front-left
        (6, 0, [(1, 0), (0, 1)]),  # front-right (mirrored)
        (0, 6, [(0, 1), (1, 0)]),  # back-left
        (6, 6, [(1, 1), (0, 0)]),  # back-right (mirrored)
    ]
    for tx, tz, merlons in towers:
        put(m, "3941", tx, tz, 1, color="dark bluish gray")
        put(m, "3941", tx, tz, 4, color="light bluish gray")
        put(m, "3941", tx, tz, 7, color="light bluish gray")
        put(m, "3941", tx, tz, 10, color="light bluish gray")
        put(m, "3022", tx, tz, 13, color="dark bluish gray")
        for dx, dz in merlons:
            put(m, "3024", tx + dx, tz + dz, 14, color="light bluish gray")

    # 4. Left, right, and back curtain walls
    # Left wall: x=0, z=2..5
    r_1x4_z = rot_for("3010", 1, 4)
    r_3710_z = rot_for("3710", 1, 4)
    r_3023_z = rot_for("3023b", 1, 2)
    r_3069_z = rot_for("3069b", 1, 2)

    for wx in (0, 7):
        put(m, "3010", wx, 2, 1, rot=r_1x4_z, color="dark bluish gray")
        put(m, "3010", wx, 2, 4, rot=r_1x4_z, color="light bluish gray")
        put(m, "3710", wx, 2, 7, rot=r_3710_z, color="dark bluish gray")
        put(m, "3023b", wx, 3, 8, rot=r_3023_z, color="light bluish gray")
        put(m, "3069b", wx, 3, 9, rot=r_3069_z, color="light bluish gray")

    # Back wall: x=2..5, z=7
    r_1x4_x = rot_for("3010", 4, 1)
    r_3710_x = rot_for("3710", 4, 1)
    r_3023_x = rot_for("3023b", 2, 1)
    r_3069_x = rot_for("3069b", 2, 1)

    put(m, "3010", 2, 7, 1, rot=r_1x4_x, color="dark bluish gray")
    put(m, "3010", 2, 7, 4, rot=r_1x4_x, color="light bluish gray")
    put(m, "3710", 2, 7, 7, rot=r_3710_x, color="dark bluish gray")
    put(m, "3023b", 3, 7, 8, rot=r_3023_x, color="light bluish gray")
    put(m, "3069b", 3, 7, 9, rot=r_3069_x, color="light bluish gray")

    # 5. Front gatehouse (front at z=0..1, x=2..5)
    r_3004_z = rot_for("3004", 1, 2)
    r_3004_x = rot_for("3004", 2, 1)
    r_3020_x = rot_for("3020", 4, 2)

    # Gate threshold tile at front opening (x=3..4, z=0)
    put(m, "3069b", 3, 0, 1, rot=r_3069_x, color="dark bluish gray")

    # Two 1x2 piers at x=2 and x=5 (z=0..1)
    for px in (2, 5):
        put(m, "3004", px, 0, 1, rot=r_3004_z, color="dark bluish gray")
        put(m, "3004", px, 0, 4, rot=r_3004_z, color="light bluish gray")

    # Recessed reddish brown wooden gate at x=3..4, z=1
    put(m, "3004", 3, 1, 1, rot=r_3004_x, color="reddish brown")
    put(m, "3004", 3, 1, 4, rot=r_3004_x, color="reddish brown")

    # Lintel plate 2x4 spanning piers and gate
    put(m, "3020", 2, 0, 7, rot=r_3020_x, color="dark bluish gray")

    # Upper gatehouse wall and parapet trim (flush with front edge z=0)
    put(m, "3010", 2, 0, 8, rot=r_1x4_x, color="light bluish gray")
    put(m, "3710", 2, 0, 11, rot=r_3710_x, color="dark bluish gray")

    # Twin mirrored red cheese slopes as royal crest (high ends meeting at center)
    put(m, "54200", 3, 0, 12, rot=270, color="red")
    put(m, "54200", 4, 0, 12, rot=90, color="red")

    return m
