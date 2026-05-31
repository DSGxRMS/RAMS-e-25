import pandas as pd
import pygame
import numpy as np
from scipy.stats.qmc import PoissonDisk

df = pd.read_csv("C:/SGMH-SLAM/track.csv", header=None)
df.columns = ["label", "x", "y", "c1", "c2", "c3", "c4"]
df = df[(df["x"] != 0) & (df["y"] != 0)]

color_map = {
    "big_orange":(255, 165, 0),
    "blue":(30, 144, 255),
    "yellow":(255, 220, 0)
}

# Parameters
box_length = 4.0
box_width  = 5.0
car_length = 1.5
car_width  = 1.0
car_speed   = 0.1
car_heading = 0.0

# Initialize car position
big_orange = df[df["label"] == "big_orange"]
if not big_orange.empty:
    car_cones = big_orange.iloc[:4]
    car_x = car_cones["x"].mean()
    car_y = car_cones["y"].mean()
else:
    car_x, car_y = df["x"].mean(), df["y"].mean()

trajectory_x = [car_x]
trajectory_y = [car_y]

# Static Block Generation
sampler = PoissonDisk(d=2, radius=0.05, seed=42)  
base_block = sampler.fill_space()
base_block[:, 0] *= box_length
base_block[:, 1] *= box_width

# Center the base block pattern around its own local origin
base_block[:, 0] -= box_length / 2
base_block[:, 1] -= box_width / 2

current_idx_x = 0
current_idx_y = 0

# -----------------------------------
# PYGAME SETUP
# -----------------------------------
pygame.init()
SCREEN_W, SCREEN_H = 1400, 700
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("SLAM Visualizer")
clock = pygame.time.Clock()
font = pygame.font.SysFont("monospace", 14)

PANEL_W = SCREEN_W // 2   # each panel is 700 px wide
PANEL_H = SCREEN_H        # 700 px tall

GLOBAL_OFFSET_X = 0
LOCAL_OFFSET_X  = PANEL_W

BG_COLOR         = ( 20,  20,  20)
PANEL_LINE_COLOR = ( 80,  80,  80)
TRAJ_COLOR       = (200, 200, 200)
CAR_COLOR        = (240, 240, 240)
WHEEL_COLOR      = (120, 120, 120)
BOX_COLOR        = ( 50, 200,  50)


# Coordinate changes
def world_to_screen_global(wx, wy, x_min, x_max, y_min, y_max):
    margin = 20
    sx = int(margin + (wx - x_min) / (x_max - x_min) * (PANEL_W - 2 * margin))
    sy = int(PANEL_H - margin - (wy - y_min) / (y_max - y_min) * (PANEL_H - 2 * margin))
    return sx + GLOBAL_OFFSET_X, sy

def world_to_screen_local(lx, ly):
    VIEW_W = 350
    VIEW_H = 350
    VIEW_X = LOCAL_OFFSET_X + (PANEL_W - VIEW_W) // 2
    VIEW_Y = (PANEL_H - VIEW_H) // 2

    lx_min = car_length / 2
    lx_max = car_length / 2 + box_length
    ly_min = -box_width / 2
    ly_max = box_width / 2

    sx = VIEW_X + (lx - lx_min) / (lx_max - lx_min) * VIEW_W
    sy = VIEW_Y + VIEW_H - (ly - ly_min) / (ly_max - ly_min) * VIEW_H
    return int(sx), int(sy)

def draw_text(surface, text, pos, color=(200, 200, 200)):
    surf = font.render(text, True, color)
    surface.blit(surf, pos)


# Detect cones function 
def detect_cones(local_df):
    cones_in_box = local_df[
        (local_df["x"] >= car_length / 2) &
        (local_df["x"] <= car_length / 2 + box_length) &
        (local_df["y"] >= -box_width / 2) &
        (local_df["y"] <=  box_width / 2)]

    blue_cones   = cones_in_box[cones_in_box["label"]=='blue']
    yellow_cones = cones_in_box[cones_in_box["label"]=='yellow']

    if not blue_cones.empty and not yellow_cones.empty:
        avg_bx, avg_by = blue_cones["x"].mean(), blue_cones["y"].mean()
        avg_yx, avg_yy = yellow_cones["x"].mean(), yellow_cones["y"].mean()
        target_local_x = (avg_bx + avg_yx) / 2
        target_local_y = (avg_by + avg_yy) / 2
        steering_error = np.arctan2(target_local_y, target_local_x)

    elif not blue_cones.empty and yellow_cones.empty:
        avg_bx, avg_by = blue_cones["x"].mean(), blue_cones["y"].mean()
        target_local_x = avg_bx
        target_local_y = avg_by - 1
        steering_error = np.arctan2(target_local_y, target_local_x)

    elif not yellow_cones.empty and blue_cones.empty:
        avg_yx, avg_yy = yellow_cones["x"].mean(), yellow_cones["y"].mean()
        target_local_x = avg_yx
        target_local_y = avg_yy + 1
        steering_error = np.arctan2(target_local_y, target_local_x)

    else:
        steering_error = 0

    return steering_error


# Global axis bounds
x_min = df["x"].min() - 5
x_max = df["x"].max() + 5
y_min = df["y"].min() - 5
y_max = df["y"].max() + 5


# Main Loop #
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    # Simulation update 
    car_x += car_speed * np.cos(car_heading)
    car_y += car_speed * np.sin(car_heading)
    trajectory_x.append(car_x)
    trajectory_y.append(car_y)

    grid_idx_x = int(np.floor(car_x / box_length))
    grid_idx_y = int(np.floor(car_y / box_width))

    # Construct a local 5x5 block matrix (2 padding blocks on all sides)
    # This guarantees that a rotated car frame never clips out of the sampled zone.
    grid_list = []
    for nx in range(grid_idx_x - 2, grid_idx_x + 3):
        for ny in range(grid_idx_y - 2, grid_idx_y + 3):
            shifted_block = base_block.copy()
            # Position the blocks out into world space intervals
            shifted_block[:, 0] += nx * box_length
            shifted_block[:, 1] += ny * box_width
            grid_list.append(shifted_block)
            
    world_grid_points = np.vstack(grid_list)

    # Transform cones to local frame
    theta_rot  = -car_heading
    local_cones = []

    for label in df["label"].unique():
        subset = df[df["label"] == label]
        dx = subset["x"] - car_x
        dy = subset["y"] - car_y
        local_x = dx * np.cos(theta_rot) - dy * np.sin(theta_rot)
        local_y = dx * np.sin(theta_rot) + dy * np.cos(theta_rot)
        temp_df = pd.DataFrame({
            "label": subset["label"].values,
            "x":     local_x.values,
            "y":     local_y.values
        })
        local_cones.append(temp_df)

    local_df = pd.concat(local_cones, ignore_index=True)

    # Steering update
    steering_adjustment = detect_cones(local_df)
    car_heading += steering_adjustment

    # Translate the dynamic grid patch to the car center, then rotate it
    g_dx = world_grid_points[:, 0] - car_x
    g_dy = world_grid_points[:, 1] - car_y
    local_grid_x = g_dx * np.cos(theta_rot) - g_dy * np.sin(theta_rot)
    local_grid_y = g_dx * np.sin(theta_rot) + g_dy * np.cos(theta_rot)

    # Rotation matrix
    R = np.array([
        [np.cos(car_heading), -np.sin(car_heading)],
        [np.sin(car_heading),  np.cos(car_heading)]
    ])

    # Car triangle (global)
    local_car_pts = np.array([
        [-car_length / 2, -car_width / 2],
        [-car_length / 2,  car_width / 2],
        [ car_length / 2,  0]
    ])
    rotated_car_pts = (local_car_pts @ R.T) + [car_x, car_y]

    # Bounding box (global)
    local_box_pts = np.array([
        [car_length / 2,              -box_width / 2],
        [car_length / 2,               box_width / 2],
        [car_length / 2 + box_length,  box_width / 2],
        [car_length / 2 + box_length, -box_width / 2]
    ])
    rotated_box_pts = (local_box_pts @ R.T) + [car_x, car_y]

    # Wheels (global)
    wheel_offsets   = np.array([[car_length / 4, -car_width / 2],
                                [car_length / 4,  car_width / 2]])
    rotated_wheels  = (wheel_offsets @ R.T) + [car_x, car_y]


    # DRAW
    screen.fill(BG_COLOR)

    # Panel divider
    pygame.draw.line(screen, PANEL_LINE_COLOR, (PANEL_W, 0), (PANEL_W, PANEL_H), 2)

    # GLOBAL PANEL
    # Cones
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        col = color_map.get(label, (255, 255, 255))
        for _, row in subset.iterrows():
            px, py = world_to_screen_global(row["x"], row["y"], x_min, x_max, y_min, y_max)
            pygame.draw.circle(screen, col, (px, py), 4)

    # Trajectory
    if len(trajectory_x) > 1:
        traj_pts = [world_to_screen_global(tx, ty, x_min, x_max, y_min, y_max)
                    for tx, ty in zip(trajectory_x, trajectory_y)]
        pygame.draw.lines(screen, TRAJ_COLOR, False, traj_pts, 1)

    # Car triangle
    car_screen_pts = [world_to_screen_global(p[0], p[1], x_min, x_max, y_min, y_max)
                      for p in rotated_car_pts]
    pygame.draw.polygon(screen, CAR_COLOR, car_screen_pts)

    # Bounding box
    box_screen_pts = [world_to_screen_global(p[0], p[1], x_min, x_max, y_min, y_max)
                      for p in rotated_box_pts]
    pygame.draw.lines(screen, BOX_COLOR, True, box_screen_pts, 1)

    # Wheels
    for wp in rotated_wheels:
        wx_s, wy_s = world_to_screen_global(wp[0], wp[1], x_min, x_max, y_min, y_max)
        # scale wheel radius to screen
        wheel_r_px = max(2, int(0.15 / (x_max - x_min) * (PANEL_W - 40)))
        pygame.draw.circle(screen, WHEEL_COLOR, (wx_s, wy_s), wheel_r_px)

    draw_text(screen, "Global Track View", (GLOBAL_OFFSET_X + 10, 10))


    # LOCAL PANEL 
    VIEW_W = 350
    VIEW_H = 350
    VIEW_X = LOCAL_OFFSET_X + (PANEL_W - VIEW_W) // 2
    VIEW_Y = (PANEL_H - VIEW_H) // 2

    # Draw viewport border
    pygame.draw.rect(
        screen,
        (0, 255, 0),
        (VIEW_X, VIEW_Y, VIEW_W, VIEW_H),
        2
    )

    # Only show cones inside the FOV box
    visible_cones = local_df[
        (local_df["x"] >= car_length / 2) &
        (local_df["x"] <= car_length / 2 + box_length) &
        (local_df["y"] >= -box_width / 2) &
        (local_df["y"] <= box_width / 2)
    ]

    for _, row in visible_cones.iterrows():
        col = color_map.get(row["label"], (255, 255, 255))
        px, py = world_to_screen_local(row["x"], row["y"])
        pygame.draw.circle(screen, col, (px, py), 5)

    # Local car
    local_car_local_pts = np.array([
        [-car_length / 2, -car_width / 2],
        [-car_length / 2,  car_width / 2],
        [ car_length / 2,  0]
    ])

    local_car_screen = [
        world_to_screen_local(p[0], p[1])
        for p in local_car_local_pts
    ]

    pygame.draw.polygon(screen, CAR_COLOR, local_car_screen)

    # Local bounding box
    local_box_screen = [
        world_to_screen_local(p[0], p[1])
        for p in local_box_pts
    ]

    pygame.draw.lines(
        screen,
        BOX_COLOR,
        True,
        local_box_screen,
        2
    )

    draw_text(screen, "Local Planner View", (LOCAL_OFFSET_X + 10, 10))
    pygame.display.flip()
    clock.tick(33)   # ~30 fps  

pygame.quit()