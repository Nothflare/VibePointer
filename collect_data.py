monitor = get_monitors()[0]
SCREEN_WIDTH = monitor.width
SCREEN_HEIGHT = monitor.height

TARGET_RADIUS = 15
POLLING_RATE = 125  # 125 Hz
NUM_TARGETS = 300    # Number of targets to collect

def collect_mouse_data():
    try:
        pygame.init()
    except pygame.error:
        print("Pygame initialization failed, please ensure running in an environment with graphical interface.")
        return []

    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.FULLSCREEN)
    pygame.display.set_caption("Data collection in progress (please click the green dots)")
    # Use Pygame Clock to precisely control refresh rate
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 30)

    data = []
    targets_clicked = 0
    running = True

    # Initialize mouse position and first target
    pygame.mouse.set_pos(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
    start_pos = pygame.mouse.get_pos()
    target_pos = generate_new_target(start_pos)

    print(f"Starting data collection. Target count: {NUM_TARGETS}.")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = pygame.mouse.get_pos()
                dist = math.sqrt((mx - target_pos[0])**2 + (my - target_pos[1])**2)
                if dist <= TARGET_RADIUS:
                    targets_clicked += 1
                    print(f"Completed {targets_clicked}/{NUM_TARGETS}.")

                    if targets_clicked >= NUM_TARGETS:
                        running = False
                        break

                    # Set new start point and target
                    start_pos = (mx, my)
                    target_pos = generate_new_target(start_pos)

        if not running:
            break

        current_pos = pygame.mouse.get_pos()
        timestamp = time.time()

        data.append({
            'timestamp': timestamp,
            'x': current_pos[0],
            'y': current_pos[1],
            'start_x': start_pos[0],
            'start_y': start_pos[1],
            'end_x': target_pos[0],
            'end_y': target_pos[1],
            'segment_id': targets_clicked
        })

        screen.fill((255, 255, 255))
        pygame.draw.circle(screen, (0, 200, 0), target_pos, TARGET_RADIUS)
        pygame.draw.circle(screen, (200, 0, 0), start_pos, 5)
        
        text = font.render(f"Progress: {targets_clicked}/{NUM_TARGETS}", True, (0, 0, 0))
        screen.blit(text, (10, 10))

        pygame.display.flip()
        clock.tick(POLLING_RATE)

    pygame.quit()
    print("Data collection completed.")
    return data

def generate_new_target(start_pos):
    """Generate target at least 150px away from start position"""
    while True:
        target_pos = (random.randint(TARGET_RADIUS, SCREEN_WIDTH - TARGET_RADIUS),
                      random.randint(TARGET_RADIUS, SCREEN_HEIGHT - TARGET_RADIUS))
        dist = math.sqrt((target_pos[0] - start_pos[0])**2 + (target_pos[1] - start_pos[1])**2)
        if dist > 150:
            return target_pos

def save_data(data, filename='mouse_trajectories.csv'):
    if not data:
        return
    keys = data[0].keys()
    with open(filename, 'w', newline='') as output_file:
        dict_writer = csv.DictWriter(output_file, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(data)
    print(f"Data saved to {filename}")

if __name__ == '__main__':
    raw_data = collect_mouse_data()
    save_data(raw_data)