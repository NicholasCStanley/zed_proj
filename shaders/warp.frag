#version 330 core

in  vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D zedTexture;   // ZED camera RGB
uniform sampler2D lutTexture;   // projector UV → camera UV
uniform sampler2D maskTexture;  // depth / segmentation mask
uniform int       useMask;      // 0 = no mask, 1 = apply mask

void main()
{
    // Look up the camera UV that this projector pixel maps to
    vec2 camUV = texture(lutTexture, TexCoord).rg;

    // Invalid mapping → black
    if (camUV.x < 0.0 || camUV.x > 1.0 ||
        camUV.y < 0.0 || camUV.y > 1.0)
    {
        FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Flip Y to match OpenGL texture coordinates (origin at bottom-left)
    vec2 flippedUV = vec2(camUV.x, 1.0 - camUV.y);

    vec4 color = texture(zedTexture, flippedUV);

    if (useMask == 1)
    {
        float m = texture(maskTexture, flippedUV).r;
        color.rgb *= m;
    }

    FragColor = color;
}
