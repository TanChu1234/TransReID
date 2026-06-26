"""
Camera configuration loading and map initialization for MCT system.
Handles both database mode and CLI argument mode.
"""
import os
import re


# Floor configuration: {floor_num: (folder_name, map_image_file)}
FLOOR_MAP_CONFIG = {
    1: ("", "Layout.jpg"),
}

FLAT_CALIB_DIR = "calib"
FLAT_MAP_IMAGE = "Layout.jpg"


def _single_floor_num():
    """Floor id used when image2map is a single flat office layout."""
    return int(os.environ.get("MCT_SINGLE_FLOOR_NUM", "1"))


def _is_flat_office_layout(map_dir="image2map"):
    return (
        os.path.isdir(os.path.join(map_dir, FLAT_CALIB_DIR))
        and os.path.exists(os.path.join(map_dir, FLAT_MAP_IMAGE))
    )


def _get_floor_map_config(map_dir="image2map"):
    if _is_flat_office_layout(map_dir):
        return {
            _single_floor_num(): ("", FLAT_MAP_IMAGE)
        }
    return FLOOR_MAP_CONFIG


def initialize_maps(map_dir="image2map"):
    """
    Initialize Map objects for all available floors.
    
    Args:
        map_dir: Base directory for map data (default: 'image2map')
    
    Returns:
        dict: {floor_num: Map} for successfully loaded floors
    """
    # Import here to avoid circular imports (map.py is in image2map/)
    from map import Map
    
    floor_map_config = _get_floor_map_config(map_dir)
    layout_label = "single office floor" if _is_flat_office_layout(map_dir) else "all floors"
    print(f"Initializing Map Visualization for {layout_label}...")
    mappers = {}
    
    for floor_num, (folder, img_file) in floor_map_config.items():
        map_img_path = os.path.join(map_dir, folder, img_file) if folder else os.path.join(map_dir, img_file)
        if not os.path.exists(map_img_path):
            print(f"⚠️ Map image not found for Floor {floor_num}: {map_img_path}")
            continue
        try:
            mapper = Map(
                map_image_path=map_img_path,
                mm_per_pixel_x=14.44,
                mm_per_pixel_y=14.44
            )
            mappers[floor_num] = mapper
            print(f"✅ Map Floor {floor_num} initialized successfully")
        except Exception as e:
            print(f"⚠️ Failed to initialize Map Floor {floor_num}: {e}")
    
    # Load ROIs from database (preferred) or fall back to YAML
    _load_rois_for_maps(mappers, map_dir)
    
    print(f"📊 Total mappers initialized: {len(mappers)} / {len(floor_map_config)}")
    return mappers


def _load_rois_for_maps(mappers, map_dir="image2map"):
    """
    Load ROIs from database for all mappers. Falls back to YAML if DB unavailable.
    """
    db_loaded = False
    flat_layout = _is_flat_office_layout(map_dir)
    single_floor = _single_floor_num() if flat_layout else None
    
    try:
        from database.db_config import load_all_config
        
        print("🗄️  Loading ROIs from database...")
        config = load_all_config()
        
        if flat_layout:
            all_rois = []
            for floor in config['floors'].values():
                all_rois.extend(floor.rois)
            if single_floor in mappers and all_rois:
                mappers[single_floor].load_rois_from_list(all_rois)
                print(f"   📍 Floor {single_floor} (Flat Layout): {len(all_rois)} ROIs from DB")
                db_loaded = True
        else:
            for floor_id, floor in config['floors'].items():
                floor_num = floor.floor_num
                if floor_num in mappers and floor.rois:
                    mappers[floor_num].load_rois_from_list(floor.rois)
                    print(f"   📍 Floor {floor_num} (mapped from DB Area {floor.name}): {len(floor.rois)} ROIs from DB")
                    db_loaded = True
        
        if db_loaded:
            print("✅ ROIs loaded from database")
            return
            
    except Exception as e:
        print(f"⚠️ Failed to load ROIs from database: {e}")
        import traceback
        traceback.print_exc()
    
    # Fallback: load from YAML files
    if flat_layout:
        rois_path = os.path.join(map_dir, "rois.yaml")
        if os.path.exists(rois_path):
            print("📂 Loading single-floor ROIs from image2map/rois.yaml...")
            for mapper in mappers.values():
                mapper.load_rois_from_yaml(rois_path)
        else:
            print("ℹ️ Single-floor layout has no image2map/rois.yaml; continuing without ROIs")
        return
        
    print("📂 Falling back to YAML ROI files...")
    for floor_num, mapper in mappers.items():
        folder = FLOOR_MAP_CONFIG.get(floor_num, ("", ""))[0]
        if folder:
            rois_path = os.path.join(map_dir, folder, "rois.yaml")
            if os.path.exists(rois_path):
                mapper.load_rois_from_yaml(rois_path)


def _normalize_calib_name(value):
    if not value:
        return None
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _camera_calib_candidates(cam, cam_index):
    raw_candidates = [
        cam.get("calib_id"),
        cam.get("map_id"),
        cam.get("id"),
        cam.get("ip"),
        cam.get("camera_id"),
        cam.get("name"),
    ]

    candidates = []
    for value in raw_candidates:
        if not value:
            continue
        candidates.append(str(value))
        normalized = _normalize_calib_name(value)
        if normalized:
            candidates.append(normalized)
            match = re.search(r"(\d+)", normalized)
            if match:
                candidates.append(f"cam{int(match.group(1))}")

    candidates.append(f"cam{cam_index + 1}")

    seen = set()
    ordered = []
    for candidate in candidates:
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(candidate)
    return ordered


def _resolve_flat_calib_folder(cam, cam_index, map_dir):
    calib_root = os.path.join(map_dir, FLAT_CALIB_DIR)
    if not os.path.isdir(calib_root):
        return None

    available = [
        name for name in os.listdir(calib_root)
        if os.path.isdir(os.path.join(calib_root, name))
    ]
    by_exact = {name.lower(): name for name in available}
    by_normalized = {_normalize_calib_name(name): name for name in available}

    for candidate in _camera_calib_candidates(cam, cam_index):
        exact = by_exact.get(candidate.lower())
        if exact:
            return exact
        normalized = by_normalized.get(_normalize_calib_name(candidate))
        if normalized:
            return normalized

    numbered = sorted(
        [name for name in available if re.fullmatch(r"cam\d+", name.lower())],
        key=lambda value: int(re.search(r"\d+", value).group())
    )
    if cam_index < len(numbered):
        fallback = numbered[cam_index]
        print(
            f"   ℹ️ No exact calib match for {cam.get('id')}; "
            f"using sequential fallback {fallback}"
        )
        return fallback
    return None


def load_cameras_from_db(args):
    """
    Load camera configuration from PostgreSQL database.
    
    Args:
        args: Parsed argparse Namespace with use_db, floors, etc.
    
    Returns:
        list: Active camera dicts [{'id', 'url', 'floor', 'name', 'ip', 'inout'}, ...]
              or empty list on failure
    """
    try:
        from database.db_config import load_all_config, generate_active_cameras_list
    except ImportError:
        print("⚠️ Database config module not available")
        return []
    
    print("\n" + "="*60)
    print("🗄️  Loading camera configuration from DATABASE")
    print("="*60)
    
    floor_filter = None
    if hasattr(args, 'floors') and args.floors:
        floor_filter = [f.strip() for f in args.floors.split(',')]
        print(f"📌 Filtering floors: {floor_filter}")
    
    try:
        db_config = load_all_config(floor_filter=floor_filter)
        active_cameras = generate_active_cameras_list(db_config['cameras'])
        print(f"✅ Loaded {len(active_cameras)} cameras from database")
        
        for cam in active_cameras:
            print(f"   - {cam['name']} ({cam['id']}) -> Floor {cam['floor']} [{cam['inout']}]")
        
        return active_cameras
    except Exception as e:
        print(f"❌ Failed to load from database: {e}")
        print("⚠️ Falling back to command-line arguments...")
        import traceback
        traceback.print_exc()
        return []


def load_cameras_from_args(args):
    """
    Load camera configuration from command-line arguments (legacy mode).
    
    Args:
        args: Parsed argparse Namespace
    
    Returns:
        list: Active camera dicts
    """
    print("\n📋 Using command-line arguments for camera configuration")
    active_cameras = []
    
    if hasattr(args, 'rtsp1') and args.rtsp1:
        active_cameras.append({'id': 'cam1', 'url': args.rtsp1, 'floor': getattr(args, 'floor_cam1', 3)})
    if hasattr(args, 'rtsp2') and args.rtsp2:
        active_cameras.append({'id': 'cam2', 'url': args.rtsp2, 'floor': getattr(args, 'floor_cam2', 3)})
    if hasattr(args, 'rtsp3') and args.rtsp3:
        active_cameras.append({'id': 'cam3', 'url': args.rtsp3, 'floor': getattr(args, 'floor_cam3', 3)})
    if hasattr(args, 'rtsp4') and args.rtsp4:
        active_cameras.append({'id': 'cam4', 'url': args.rtsp4, 'floor': getattr(args, 'floor_cam4', 3)})
    if hasattr(args, 'rtsp1T1') and args.rtsp1T1:
        active_cameras.append({
            'id': 'cam1T1',
            'url': args.rtsp1T1,
            'floor': getattr(args, 'floor_cam1T1', 1),
            'map_id': 'cam1'
        })
    
    return active_cameras


def register_cameras_to_maps(active_cameras, mappers, map_dir="image2map"):
    """
    Register cameras to their floor maps using calibration files.
    
    Args:
        active_cameras: List of camera dicts
        mappers: Dict of {floor_num: Map}
        map_dir: Base directory for calibration data
    
    Returns:
        dict: cam_id -> floor_num mapping
    """
    cam_id_to_floor = {}
    
    flat_layout = _is_flat_office_layout(map_dir)
    single_floor = _single_floor_num()

    for cam_index, cam in enumerate(active_cameras):
        cam_id = cam['id']  # IP address (e.g., '10.29.98.52')
        floor = single_floor if flat_layout else cam['floor']
        cam['floor'] = floor
        cam_id_to_floor[cam_id] = floor

        if flat_layout:
            calib_folder = _resolve_flat_calib_folder(cam, cam_index, map_dir)
            if calib_folder:
                intrinsic_path = os.path.join(map_dir, FLAT_CALIB_DIR, calib_folder, "intrinsic.yaml")
                extrinsic_path = os.path.join(map_dir, FLAT_CALIB_DIR, calib_folder, "extrinsic.yaml")
            else:
                intrinsic_path = os.path.join(map_dir, FLAT_CALIB_DIR, "<camera>", "intrinsic.yaml")
                extrinsic_path = os.path.join(map_dir, FLAT_CALIB_DIR, "<camera>", "extrinsic.yaml")
        else:
            floor_folder = f"F{floor}"

            # cam_id is IP address, which matches calibration folder names
            # e.g., image2map/F3/10.29.98.58/intrinsic.yaml
            calib_folder = cam_id
            intrinsic_path = os.path.join(map_dir, floor_folder, f"{calib_folder}/intrinsic.yaml")
            extrinsic_path = os.path.join(map_dir, floor_folder, f"{calib_folder}/extrinsic.yaml")
        
        cam_name = cam.get('name', cam_id)
        
        if not os.path.exists(intrinsic_path) or not os.path.exists(extrinsic_path):
            print(f"⚠️ Calibration not found for {cam_id} ({cam_name}) on Floor {floor}")
            print(f"   Expected: {intrinsic_path}")
            print(f"   Skipping camera-to-map registration (tracking will still work)")
            continue
        
        if floor in mappers:
            mappers[floor].add_camera(
                camera_id=cam_id,
                intrinsic=intrinsic_path,
                extrinsic=extrinsic_path
            )
            print(f"   📷 Registered {cam_id} ({cam_name}) to Map Floor {floor} using {calib_folder}")
        else:
            print(f"⚠️ Warning: {cam_id} assigned to Floor {floor} but Map Floor {floor} not initialized.")
    
    return cam_id_to_floor
