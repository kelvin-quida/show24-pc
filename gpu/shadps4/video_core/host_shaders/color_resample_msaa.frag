// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: nearest resample of a multisampled color image between native and reduced scene targets.

#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

layout (binding = 0, set = 0) uniform texture2DMS src_color;

layout (location = 0) in vec2 uv;
layout (location = 0) out vec4 out_color;

void main() {
    const ivec2 size = textureSize(src_color);
    const ivec2 coord = min(ivec2(uv * vec2(size)), size - 1);
    out_color = texelFetch(src_color, coord, gl_SampleID);
}
