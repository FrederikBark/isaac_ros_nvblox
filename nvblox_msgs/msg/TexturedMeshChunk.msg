# One chunk of a simplified, textured mesh (nvblox_textured_mesh exporter).
#
# The map is cut into cubic chunks of chunk_size; chunk (x, y, z) holds the triangles whose centroid
# lies in [x, x + 1) * chunk_size (same for y, z) in header.frame_id. Chunk borders are kept exact
# when simplifying, so neighbouring chunks meet without cracks (shared border vertices are equal).

std_msgs/Header header  # frame_id: frame of positions / normals (nvblox's global frame)
uint32 export_id        # export round that produced this message
uint32 version          # changes only when the chunk's content changes (resent chunks keep it)
int32 x
int32 y
int32 z
float32 chunk_size      # m
bool removed            # the chunk no longer exists (all arrays empty)

float32[] positions     # x, y, z per vertex (m)
float32[] normals       # nx, ny, nz per vertex (unit, smooth, consistent across chunk borders)
float32[] uvs           # u, v per vertex in [0, 1], glTF / Godot convention: origin at the top-left
                        # corner of the texture image, v grows downwards (row 0 = v 0)
uint32[] triangles      # 3 vertex indices per triangle, counter-clockwise seen from outside
                        # (front side = side the sensors observed)

string texture_format   # "jpeg"
uint8[] texture         # encoded texture image (sRGB), one atlas per chunk
uint32 texture_width
uint32 texture_height
