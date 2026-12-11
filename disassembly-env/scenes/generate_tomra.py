"""Generate a simplified MuJoCo (MJCF) model of a TOMRA reverse vending ("Pfand") machine.

Frame convention: +x = out of the machine front, +y = to the user's right when facing
the machine, +z = up. Origin = centre of the footprint on the floor.
All dimensions are PLACEHOLDERS (metres) - edit the DIM block and re-run.
"""
import json, math, pathlib

# ----------------------------- PLACEHOLDER DIMENSIONS -----------------------------
D, W, H = 0.65, 0.75, 1.91        # depth (x), width (y) = PLACEHOLDERS; height (z) = 191 cm MEASURED
FEET = 0.18                        # MEASURED: levelling screws are 18 cm long -> cabinet bottom 18 cm above floor
FOOT_R, PAD_R = 0.008, 0.03        # levelling-screw rod radius / floor pad radius (placeholders)
T = 0.02                           # sheet-metal wall thickness
DOOR_Z0, DOOR_Z1 = 0.30, 1.88      # door bottom / top (global z)  (placeholders)
DOOR_T = 0.02                      # door front-plate thickness
RET = 0.12                         # depth of the door's side bezel (wraps around the cabinet side)
INSET = 0.05                       # cabinet side walls are inset this much per side (bezel wraps over them)
INLET_Z_G = 1.47                   # inlet centre height above floor (estimated from photo)
INLET_C = (0.28, INLET_Z_G - 0.302) # bottle inlet centre in door coords (y from hinge, z from door bottom)
INLET_S = 0.19                     # inlet opening size (square approx. of round hole)
OUTLET = (0.12, 0.60, 0.05, 0.55)  # lower return-chute opening (y0,y1,z0,z1) in door coords
SCREEN = (0.46, 0.70, 1.15, 1.40)  # display rect on door outer face
LOCK_Z_G = 1.24                    # MEASURED: latch pivot height above floor
HANDLE_LEN = 0.09                  # MEASURED: latch handle length 9 cm
LOCK_Z = LOCK_Z_G - (DOOR_Z0 + 0.002)  # in door coords
ROBOT = "ur20"                     # arm on the pedestal: "ur20" (default) or "ur10e"; always with the OnRobot 2FG7
# Robot placement from a photo of the lab at the home pose (camera fitted to the arm); the wrist depth reads too far
# to be used for this. Yaw from the demos' depth plane fit, confirmed by the axis marker on the table.
ROBOT_DIST = 1.240                 # robot base distance in front of the closed door face (m)
ROBOT_Y = -0.104                   # base lateral offset; puts the latch handle 0.47 m to the base's side
PED_H, PED_XY = 0.68, (0.5, 0.5)   # base height above the floor, and pedestal box footprint
ROBOT_YAW = -91.07                 # degrees about z of the UR controller base frame
UR_HOME = "-1.5708 -1.5708 1.5708 -1.5708 -1.5708 0"   # UR "home" keyframe (same joint convention for UR10e/UR20)
GRIPPER_W0 = 0.035                 # OnRobot 2FG7 opening (m) in the keyframes: closed, outward-mounted fingers (35-73 mm)
# -----------------------------------------------------------------------------------

Hd = DOOR_Z1 - DOOR_Z0
out = []
def add(s, ind=2): out.append("  " * ind + s)

def box(name, pos, size, mat, extra=""):
    add(f'<geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]/2:.4f} {size[1]/2:.4f} {size[2]/2:.4f}" material="{mat}" {extra}/>')

def door_panels():
    """Door plate (local y,z rect [0,W]x[0,Hd]) minus rectangular holes, as boxes."""
    ic = INLET_C; h = INLET_S / 2
    holes = [(ic[0]-h, ic[0]+h, ic[1]-h, ic[1]+h), OUTLET]
    ys = sorted({0, Wd, *[v for hh in holes for v in hh[:2]]})
    zs = sorted({0, Hd-0.004, *[v for hh in holes for v in hh[2:]]})
    n = 0
    for y0, y1 in zip(ys, ys[1:]):
        for z0, z1 in zip(zs, zs[1:]):
            cy, cz = (y0+y1)/2, (z0+z1)/2
            if any(a0 <= cy <= a1 and b0 <= cz <= b1 for a0, a1, b0, b1 in holes):
                continue
            box(f"door_panel_{n}", (DOOR_T/2, cy, cz), (DOOR_T, y1-y0, z1-z0), "door_paint"); n += 1

def tube(name, cy, cz, r_in, length, x0, nseg=24, wall=0.006):
    """Round inlet liner made of thin boxes (axis along x)."""
    for i in range(nseg):
        a = 2*math.pi*i/nseg
        seg = 2*r_in*math.tan(math.pi/nseg) + 0.004
        py, pz = cy + (r_in+wall/2)*math.cos(a), cz + (r_in+wall/2)*math.sin(a)
        add(f'<geom name="{name}_{i}" type="box" pos="{x0+length/2:.4f} {py:.4f} {pz:.4f}" '
            f'size="{length/2:.4f} {seg/2:.4f} {wall/2:.4f}" euler="{math.degrees(a)+90:.3f} 0 0" '
            f'material="steel" />')

xf, xb = D/2, -D/2
Wc = W - 2*INSET                   # cabinet carcass width
Wd = W - 0.008                     # door width (small gap)
zl_g = DOOR_Z0 + 0.002 + LOCK_Z    # lock axis, global z

# sensor-module constants (measured from photos / placeholders)
HOOK_Z = 0.330                           # top of the door's hanger rail, relative to hex centre
MOD_W, MOD_H = 0.40, 0.55
MOD_TOP, MOD_BOT = 0.29, -0.26          # board top / bottom edge, z relative to hex centre
MOD_X = -0.004                           # module origin x in door coords (PCB 4 mm behind the door plate)
MOD_YH = INLET_C[0]                      # hex centre y in door coords
HEX = [(0, 0.118), (0.114, 0.057), (0.114, -0.057), (0, -0.117), (-0.114, -0.057), (-0.114, 0.057)]  # (photo-u, v)
add('<mujoco model="tomra_pfand_machine">', 0)
add('<compiler angle="degree" autolimits="true"/>', 1)
add('<option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>', 1)
add('<visual><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/></visual>', 1)
add('<default>', 1)
add('<default class="metal"><geom friction="0.6 0.005 0.0001" condim="3"/></default>', 2)
add('<default class="rail"><joint damping="30" frictionloss="3" armature="0.01"/></default>', 2)
add('<default class="hinge"><joint damping="2" frictionloss="0.3" armature="0.02"/></default>', 2)
add('</default>', 1)
add('<asset>', 1)
add('<texture name="grid" type="2d" builtin="checker" rgb1=".78 .78 .8" rgb2=".72 .72 .74" width="256" height="256"/>', 2)
add('<material name="floor" texture="grid" texrepeat="6 6" reflectance="0.05"/>', 2)
add('<material name="body_paint" rgba="0.17 0.17 0.18 1"/>', 2)
add('<material name="door_paint" rgba="0.12 0.12 0.13 1"/>', 2)
add('<material name="panel_grey" rgba="0.38 0.39 0.41 1"/>', 2)
add('<material name="steel" rgba="0.65 0.66 0.68 1"/>', 2)
add('<material name="glass" rgba="0.05 0.08 0.1 0.9"/>', 2)
add('<material name="screen" rgba="0.55 0.7 0.85 1"/>', 2)
add('<material name="green" rgba="0.1 0.6 0.25 1"/>', 2)
add('<material name="black" rgba="0.03 0.03 0.03 1"/>', 2)
add('<material name="acrylic" rgba="0.75 0.8 0.85 0.28"/>', 2)
add('<material name="alu" rgba="0.72 0.74 0.76 1"/>', 2)
add('<material name="wall" rgba="0.93 0.94 0.95 1"/>', 2)
add(f'<model name="arm" file="../robots/universal_robots_{ROBOT}/{ROBOT}_2fg7.xml"/>', 2)
add('</asset>', 1)
add('<worldbody>', 1)
add('<light pos="1 -1 3" dir="-0.3 0.3 -1" diffuse=".8 .8 .8" castshadow="true"/>', 2)
add('<light pos="-1 1 3" dir="0.3 -0.3 -1" diffuse=".4 .4 .4" castshadow="false"/>', 2)
add('<geom name="floor" type="plane" size="4 4 0.05" material="floor"/>', 2)
add('<geom name="lab_wall" type="box" pos="-0.75 0 1.5" size="0.02 2 1.5" material="wall" contype="0" conaffinity="0"/>', 2)
add('<camera name="front_left" pos="2.6 1.9 1.6" xyaxes="-0.59 0.81 0 -0.27 -0.2 0.94" />', 2)
add('<camera name="front" pos="3.0 0 1.1" xyaxes="0 1 0 -0.1 0 1"/>', 2)

# ------------------------------ cabinet (static) ------------------------------
add('<body name="cabinet" pos="0 0 0" childclass="metal">', 2)
zc = FEET + (H-FEET)/2
box("side_left",  (0, -Wc/2+T/2, zc), (D, T, H-FEET), "panel_grey")
box("side_right", (0,  Wc/2-T/2, zc), (D, T, H-FEET), "panel_grey")
box("back",   (xb+T/2, 0, zc), (T, Wc-2*T, H-FEET), "panel_grey")
box("top",    (0, 0, H-T/2), (D-2*T, Wc-2*T, T), "panel_grey")
box("floor_plate", (0, 0, FEET+T/2), (D-2*T, Wc-2*T, T), "panel_grey")
# fixed front: upper hood and lower kick strip
box("front_upper", (xf-T/2, 0, (DOOR_Z1+H)/2), (T, W, H-DOOR_Z1), "body_paint")
box("front_lower", (xf-T/2, 0, (FEET+DOOR_Z0)/2), (T, W, DOOR_Z0-FEET), "body_paint")
# catch tab on the cabinet's right side the latch cam hooks against
box("lock_catch", (xf+0.002-0.012, W/2-0.044, zl_g-0.017), (0.02, 0.016, 0.026), "steel")
# levelling screws (18 cm) with floor pads
for sx in (-1, 1):
    for sy in (-1, 1):
        fx, fy = sx*(D/2-0.05), sy*(Wc/2-0.05)
        add(f'<geom name="foot_rod_{sx}_{sy}" type="cylinder" pos="{fx:.3f} {fy:.3f} {(FEET+0.01)/2:.4f}" size="{FOOT_R} {(FEET-0.01)/2:.4f}" material="steel"/>')
        add(f'<geom name="foot_pad_{sx}_{sy}" type="cylinder" pos="{fx:.3f} {fy:.3f} 0.005" size="{PAD_R} 0.005" material="black"/>')
add('</body>', 2)

# ---------------------- interior modules (disassembly targets) ----------------------
add('<!-- Receipt printer module on a pull-out rail (slides toward the front) -->', 2)
add('<body name="printer_module" pos="0.02 0.15 0.85" childclass="metal">', 2)
add('<joint name="printer_slide" class="rail" type="slide" axis="1 0 0" range="0 0.28"/>', 3)
add('<inertial pos="0 0 0" mass="2.5" diaginertia="0.02 0.02 0.02"/>', 3)
box("printer_body", (0, 0, 0), (0.30, 0.16, 0.12), "black")
box("printer_frame", (0.0, 0, -0.07), (0.32, 0.20, 0.015), "steel")
box("paper_roll", (-0.05, 0, 0.12), (0.04, 0.10, 0.14), "wall", 'contype="0" conaffinity="0"')
box("green_guide", (0.10, 0, 0.065), (0.06, 0.12, 0.02), "green")
add('</body>', 2)

add('<!-- Collection bin / return tray (slides toward the front) -->', 2)
add('<body name="bin" pos="-0.09 -0.05 0.415" childclass="metal">', 2)
add('<joint name="bin_slide" class="rail" type="slide" axis="1 0 0" range="0 0.30"/>', 3)
add('<inertial pos="0 0 0" mass="4" diaginertia="0.1 0.1 0.1"/>', 3)
box("bin_floor", (0, 0, -0.09), (0.40, 0.46, 0.012), "black")
box("bin_left",  (0, -0.23, 0), (0.40, 0.012, 0.18), "black")
box("bin_right", (0,  0.23, 0), (0.40, 0.012, 0.18), "black")
box("bin_back",  (-0.20, 0, 0), (0.012, 0.46, 0.18), "black")
add('</body>', 2)
# fixed shelf the bin rides on + bottle chute behind the inlet
add('<body name="interior_fixed" pos="0 0 0">', 2)
box("bin_shelf", (-0.10, -0.05, 0.305), (0.50, 0.50, 0.01), "steel")
box("scanner_housing", (-0.20, -0.095, INLET_Z_G), (0.20, 0.30, 0.30), "black", 'contype="0" conaffinity="0"')
box("controller_unit", (-0.22, 0.20, 1.20), (0.12, 0.22, 0.30), "green", 'contype="0" conaffinity="0"')
add('</body>', 2)

# ---------------------------------- front door ----------------------------------
add('<!-- Front service door: hinged on the user\'s left (-y), swings outward (+x). -->', 2)
add(f'<body name="door" pos="{xf+0.002:.4f} {-W/2+0.004:.4f} {DOOR_Z0+0.002:.4f}" childclass="metal">', 2)
add('<joint name="door_hinge" class="hinge" type="hinge" axis="0 0 1" range="-115 0" ref="0"/>', 3)
add(f'<inertial pos="0 {W/2} {Hd/2}" mass="12" diaginertia="2.0 2.0 0.5"/>', 3)
door_panels()
# display glass + decorative posters
box("screen_glass", (DOOR_T+0.002, (SCREEN[0]+SCREEN[1])/2, (SCREEN[2]+SCREEN[3])/2),
    (0.004, SCREEN[1]-SCREEN[0], SCREEN[3]-SCREEN[2]), "screen", 'contype="0" conaffinity="0"')
box("receipt_slot", (DOOR_T+0.001, 0.60, 0.72), (0.002, 0.10, 0.012), "black", 'contype="0" conaffinity="0"')
# bottle-inlet liner (round tunnel through the door) + ring
tube("inlet_liner", INLET_C[0], INLET_C[1], INLET_S/2-0.006, DOOR_T, 0.0)
add(f'<geom name="inlet_ring" type="cylinder" pos="{DOOR_T+0.002} {INLET_C[0]} {INLET_C[1]}" '
    f'euler="0 90 0" size="{INLET_S/2+0.015:.3f} 0.002" material="steel" contype="0" conaffinity="0"/>', 3)
# return-chute lip
box("outlet_lip", (DOOR_T-0.01, (OUTLET[0]+OUTLET[1])/2, OUTLET[2]-0.01),
    (0.14, OUTLET[1]-OUTLET[0], 0.015), "steel")
# side bezel (wraps the cabinet side) - carries the pivot handle
box("bezel_right", (-RET/2+DOOR_T, Wd-0.01, (Hd-0.004)/2), (RET, 0.02, Hd-0.004), "door_paint")
box("bezel_left",  (-RET/2+DOOR_T, 0.01, (Hd-0.004)/2), (RET, 0.02, Hd-0.004), "door_paint", 'contype="0" conaffinity="0"')  # visual only (would sweep into the cabinet near the hinge)
LX = -0.08                                       # handle axis x (local), inside the bezel depth
box("lock_plate", (LX, Wd+0.002, LOCK_Z), (0.07, 0.004, 0.12), "steel", 'contype="0" conaffinity="0"')
add(f'<geom name="key_cylinder" type="cylinder" pos="{LX} {Wd+0.005} {LOCK_Z-0.035}" euler="90 0 0" size="0.008 0.003" material="steel" contype="0" conaffinity="0"/>', 3)
# pivot T-handle: rotate +90deg about -y to unlock, then pull it to swing the door open
add(f'<body name="lock_handle" pos="{LX} {Wd} {LOCK_Z}">', 3)
add('<joint name="lock_turn" class="hinge" type="hinge" axis="0 -1 0" range="0 90"/>', 4)
add('<inertial pos="0 0.02 0" mass="0.15" diaginertia="0.0002 0.0002 0.0002"/>', 4)
box("handle_grip", (0, 0.02, 0.0), (0.035, 0.03, HANDLE_LEN), "black")         # T-grip, vertical when locked
box("handle_knob", (0, 0.038, 0.0), (0.045, 0.008, HANDLE_LEN*0.6), "black")
add('<geom name="lock_shaft" type="cylinder" pos="0 -0.0035 0" euler="90 0 0" size="0.008 0.0185" material="steel"/>', 4)
# latch hook inside the bezel: arm points forward (+x) when locked and butts against the catch (force along the arm,
# so the catch cannot back-drive the handle); turning the handle swings the arm up (+z) out of the catch's way
box("latch_link", (0, -0.0265, 0), (0.02, 0.009, 0.02), "steel")
box("latch_cam", (0.0225, -0.036, -0.012), (0.045, 0.010, 0.030), "steel")
add('</body>', 3)
# hanger rail the module's top hooks rest on (fixed to the door plate)
box("module_rail", (-0.0025, MOD_YH, INLET_C[1]+HOOK_Z-0.006), (0.005, 0.40, 0.012), "steel")
# retaining lips on the inner (-x) side of the hook tabs: the module must be LIFTED ~3 cm (tabs clear the lips) before it can be pulled out
for sg in (1, -1):
    box(f"module_lip_{sg}", (-0.0113, MOD_YH+sg*0.18, INLET_C[1]+0.308), (0.003, 0.03, 0.02), "steel")
for sg in (1, -1):   # end stops keep the module from sliding sideways along the rail
    box(f"module_rail_stop_{sg}", (-0.0025, MOD_YH+sg*0.206, INLET_C[1]+HOOK_Z+0.01), (0.008, 0.008, 0.04), "steel")
# latch under the module's bottom edge: pull it DOWN to release the module, then the module can be pulled out (-x)
add(f'<body name="module_latch" pos="0 {MOD_YH} {INLET_C[1]+MOD_BOT-0.012}">', 3)
add('<joint name="latch_slide" class="rail" type="slide" axis="0 0 -1" range="0 0.06"/>', 4)
add('<inertial pos="-0.03 0 0" mass="0.05" diaginertia="0.00002 0.00002 0.00002"/>', 4)
box("latch_arm", (-0.03375, 0, 0), (0.0675, 0.04, 0.008), "steel")
box("latch_tab", (-0.0647, 0, 0.029), (0.0057, 0.04, 0.066), "green")
add('</body>', 3)
add('</body>', 2)


# ------------------- sensor module (hangs on the inside of the door) -------------------
# Module frame: origin = centre of the hex opening on the PCB's door-side face. +x toward the door/outside,
# y/z as the machine. Seen from inside the machine (as in the photos) photo-right = -y, photo-up = +z.
# Measured from photos (ruler): board ~0.43 x 0.55 m, hex opening ~0.23 wide x 0.24 tall (outer), flat sides vertical,
# pointed top/bottom. Hole sits 0.29 m below the board's top edge. Depth/mass/PCB thickness are placeholders.
def mbox(name, pos, size, mat, extra="", euler=None):
    e = f' euler="{euler[0]:.3f} 0 0"' if euler is not None else ""
    add(f'<geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
        f'size="{size[0]/2:.4f} {size[1]/2:.4f} {size[2]/2:.4f}" material="{mat}"{e} {extra}/>', 3)
mod_g = (xf + 0.002 + MOD_X, -W/2 + 0.004 + MOD_YH, DOOR_Z0 + 0.002 + INLET_C[1])
add('<!-- Sensor module: a free block. It hangs by two top hooks on a rail on the door and is held at the bottom by a latch (hold ctrl=0, ctrl=0.06 pulls it down to release). -->', 2)
add(f'<body name="sensor_module" pos="{mod_g[0]:.4f} {mod_g[1]:.4f} {mod_g[2]:.4f}" childclass="metal">', 2)
add('<freejoint name="module_free"/>', 3)
add('<inertial pos="-0.02 0 0.02" mass="3.0" diaginertia="0.04 0.04 0.07"/>', 3)
zc_m = (MOD_TOP + MOD_BOT) / 2
HW, HZ0, HZ1 = 0.232, -0.121, 0.121     # rectangular hole through board + cover around the hex tunnel (y width, z range)
def plate(prefix, x, th, mat):
    """Board with a rectangular hole: 4 boxes."""
    sw = (MOD_W - HW) / 2
    NZ = 0.25                             # top corners notched above this height (room for the door's retaining lips)
    nw = 0.049                            # remaining width of the strip above the notch
    for sg, nm in ((1, "l"), (-1, "r")):
        mbox(f"{prefix}_{nm}", (x, sg*(HW+sw)/2, (NZ+MOD_BOT)/2), (th, sw, NZ-MOD_BOT), mat)
        mbox(f"{prefix}_{nm}_up", (x, sg*(HW+nw)/2, (NZ+MOD_TOP)/2), (th, nw, MOD_TOP-NZ), mat)
    mbox(prefix+"_t", (x, 0, (HZ1+MOD_TOP)/2), (th, HW, MOD_TOP-HZ1), mat)
    mbox(prefix+"_b", (x, 0, (HZ0+MOD_BOT)/2), (th, HW, HZ0-MOD_BOT), mat)
plate("mod_pcb", -0.0008, 0.0016, "green")
plate("mod_cover", -0.056, 0.003, "acrylic")
for cy_, cz_ in [(0.185, MOD_TOP-0.03), (-0.185, MOD_TOP-0.03), (0.185, MOD_BOT+0.03), (-0.185, MOD_BOT+0.03)]:
    add(f'<geom name="mod_standoff_{int(cy_*100)}_{int(cz_*100)}" type="cylinder" pos="-0.028 {cy_} {cz_}" euler="0 90 0" size="0.006 0.028" material="steel" contype="0" conaffinity="0"/>', 3)
# hexagonal optical tunnel + connector arcs
import math as _m
for k in range(6):
    (u0, v0), (u1, v1) = HEX[k], HEX[(k+1) % 6]
    y0, y1 = -u0, -u1
    mid = ((y0+y1)/2, (v0+v1)/2); ln = _m.hypot(y1-y0, v1-v0); ang = _m.degrees(_m.atan2(v1-v0, y1-y0))
    nl = _m.hypot(*mid); n = (mid[0]/nl, mid[1]/nl)
    t = 0.02
    mbox(f"mod_hex_{k}", (-0.027, mid[0]-n[0]*t/2, mid[1]-n[1]*t/2), (0.05, ln+0.012, t), "black", euler=(ang,))
    mbox(f"mod_conn_{k}", (-0.022, mid[0]+n[0]*0.04, mid[1]+n[1]*0.04), (0.035, ln*0.9, 0.028), "black", 'contype="0" conaffinity="0"', euler=(ang,))
mbox("mod_heatsink", (-0.035, 0, 0.27), (0.03, 0.30, 0.12), "alu", 'contype="0" conaffinity="0"')
mbox("mod_heatsink_lip", (-0.02, 0, 0.335), (0.02, 0.32, 0.02), "alu", 'contype="0" conaffinity="0"')
# two L-shaped hooks at the top edge: vertical tab + toe that rests on the door's hanger rail
for hy in (0.18, -0.18):
    nm = "p" if hy > 0 else "n"
    mbox(f"mod_hook_tab_{nm}", (-0.0031, hy, 0.313), (0.003, 0.025, 0.046), "steel")
    mbox(f"mod_hook_toe_{nm}", (-0.0008, hy, HOOK_Z+0.003+0.0005), (0.0076, 0.025, 0.006), "steel")
for sgn, nm in [(1, "L"), (-1, "R")]:
    mbox(f"mod_io_strip_{nm}", (-0.02, sgn*0.175, 0.13), (0.03, 0.05, 0.30), "black", 'contype="0" conaffinity="0"')
add('</body>', 2)
# UR arm (+ 2FG7) on a pedestal box, base ROBOT_DIST in front of the machine front face. Prefix "arm_" for any ROBOT.
xf_door = xf + DOOR_T                       # outer face of the closed door
PX = xf_door + ROBOT_DIST
add(f'<body name="robot_pedestal" pos="{PX:.4f} {ROBOT_Y} {PED_H/2}">', 2)
add(f'<geom name="pedestal" type="box" size="{PED_XY[0]/2} {PED_XY[1]/2} {PED_H/2}" material="panel_grey" class="metal"/>', 3)
add(f'<frame pos="0 0 {PED_H/2}" euler="0 0 {ROBOT_YAW}"><attach model="arm" body="base" prefix="arm_"/></frame>', 3)
add('</body>', 2)
add('</worldbody>', 1)
add('<actuator>', 1)
add('<position name="door_act" joint="door_hinge" kp="60" kv="12" ctrlrange="-115 0" forcerange="-80 80"/>', 2)
add('<position name="lock_act" joint="lock_turn" kp="20" kv="1" ctrlrange="0 90" forcerange="-10 10"/>', 2)
add('<position name="printer_act" joint="printer_slide" kp="800" kv="80" ctrlrange="0 0.28"/>', 2)
add('<position name="bin_act" joint="bin_slide" kp="800" kv="80" ctrlrange="0 0.30"/>', 2)
add('<position name="latch_act" joint="latch_slide" kp="20000" kv="400" ctrlrange="0 0.06"/>', 2)
add('</actuator>', 1)
add('<sensor>', 1)
add('<jointpos name="door_angle" joint="door_hinge"/>', 2)
add('<jointpos name="lock_angle" joint="lock_turn"/>', 2)
add('<jointpos name="printer_pos" joint="printer_slide"/>', 2)
add('<jointpos name="bin_pos" joint="bin_slide"/>', 2)
add('<jointpos name="latch_pos" joint="latch_slide"/>', 2)
add('</sensor>', 1)
def module_pose(theta):
    """Module world pose when the door hinge is at angle theta (rad)."""
    hx, hy = xf + 0.002, -W/2 + 0.004
    lx, ly = MOD_X, MOD_YH
    return (hx + lx*math.cos(theta) - ly*math.sin(theta), hy + lx*math.sin(theta) + ly*math.cos(theta), mod_g[2],
            math.cos(theta/2), 0, 0, math.sin(theta/2))
add('<keyframe>', 1)
fmt = lambda v: " ".join(f"{x:.5f}" for x in v)
add(f'<key name="closed_locked" qpos="0 0 0 0 0 {fmt(module_pose(0))} {UR_HOME} 0 0" ctrl="0 0 0 0 0 {UR_HOME} {GRIPPER_W0}"/>', 2)
add(f'<key name="unlocked_open" qpos="0 0 -1.745 1.5708 0 {fmt(module_pose(-1.745))} {UR_HOME} 0 0" ctrl="-1.745 1.5708 0 0 0 {UR_HOME} {GRIPPER_W0}"/>', 2)
add('</keyframe>', 1)
add('</mujoco>', 0)

pathlib.Path(__file__).with_name("tomra_pfand_machine.xml").write_text("\n".join(l for l in out if l) + "\n")


TOOL_SPACER = 0.004   # real flange -> fingertip is 160 mm (gripper label: 16+99+45); the 2FG7 model ends at 156 mm
ROBOT_FILES = {   # robot folder, model file, its flange site line, the frame of that site (for attaching the gripper)
    "ur20": ("universal_robots_ur20", "ur20.xml", '<site name="attachment_site" pos="0 0 0" quat="1 0 0 0"/>', f'pos="0 0 {TOOL_SPACER}" quat="1 0 0 0"'),
    "ur10e": ("universal_robots_ur10e", "ur10e.xml", '<site name="attachment_site" pos="0 0.1 0" quat="-1 1 0 0"/>', 'pos="0 0.1 0" quat="-1 1 0 0"'),
}




def wrist_camera():
    """<camera> on the flange, pose from calibration/handeye.json (OpenCV optical -> MuJoCo: flip y and z)."""
    c = json.loads((pathlib.Path(__file__).resolve().parents[1] / "calibration" / "handeye.json").read_text())
    w, x, y, z = c["quat_wxyz"]
    q = (-x, w, z, -y)                      # (w,x,y,z) * 180 deg about x
    K = c["intrinsics"]
    fovy = 2 * math.degrees(math.atan(K["height"] / 2 / K["fy"]))
    return (f'<camera name="wrist" pos="{" ".join(f"{v:.4f}" for v in c["translation_m"])}" '
            f'quat="{" ".join(f"{v:.5f}" for v in q)}" fovy="{fovy:.2f}" resolution="{K["width"]} {K["height"]}"/>')


def write_arm_2fg7(robot):
    """Robot arm model (untouched) + OnRobot 2FG7 on its tool flange -> robots/<folder>/<robot>_2fg7.xml.
    MJCF cannot <attach> into a body of an attached model, so the gripper is attached in a derived copy of the arm file."""
    import re
    folder, fname, site, frame = ROBOT_FILES[robot]
    d = pathlib.Path(__file__).resolve().parents[1] / "robots" / folder
    s = (d / fname).read_text()
    assert site in s and "<asset>" in s, f"flange site not found in {fname}"
    s = re.sub(r'<mujoco model="([^"]*)">', rf'<!-- GENERATED by scenes/generate_tomra.py from {fname}: {robot} + OnRobot 2FG7. Do not edit. -->\n<mujoco model="\1_2fg7">', s, count=1)
    s = s.replace("<asset>", '<asset>\n    <model name="onrobot_2fg7" file="../onrobot_2fg7/2fg7.xml"/>', 1)
    s = s.replace(site, site + f'\n{wrist_camera() if robot == "ur20" else ""}\n<frame {frame}><attach model="onrobot_2fg7" body="base" prefix="2fg7_"/></frame>')
    s = re.sub(r'(<key name="home" qpos="[^"]*)"', r'\1 0 0"', s)
    s = re.sub(r'(<key name="home"[^>]*ctrl="[^"]*)"', rf'\1 {GRIPPER_W0}"', s)
    (d / f"{robot}_2fg7.xml").write_text(s)


write_arm_2fg7(ROBOT)
print("wrote tomra_pfand_machine.xml")
