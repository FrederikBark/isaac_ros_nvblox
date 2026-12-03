# All chunks of the current textured mesh (latched): a receiver that misses chunks can compare and
# call the exporter's ~/resync service.

std_msgs/Header header  # frame_id: frame of the chunk positions
uint32 export_id
float32 chunk_size
int32[] keys            # x, y, z per chunk
uint32[] versions       # TexturedMeshChunk.version per chunk
