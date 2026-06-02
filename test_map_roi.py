import sys
sys.path.append('.')
sys.path.append('./image2map')
from mct.core.camera_config import initialize_maps
mappers = initialize_maps("image2map")
print("Mappers:", list(mappers.keys()))
for floor, mapper in mappers.items():
    print(f"Floor {floor}: {len(mapper.rois)} ROIs")
