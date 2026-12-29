/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
// NVIDIA dxvk-remix bdd005db, src/dxvk/shaders/rtx/utility/froxel.slangh
module remix_froxel;

public float depthSliceToViewZ(
  uint depthSlices, float depthSliceDistributionExponent, float maxDistance, float nearPlane,
  float depthSlice, bool invertViewZ)
{
  const float viewZSign = invertViewZ ? -1.0f : 1.0f;
  const float positiveViewZ = pow(saturate(depthSlice / float(depthSlices)), depthSliceDistributionExponent) * maxDistance;

  // Note: Offset the froxel grid from the near plane, applying the proper view Z sign to both the near plane value
  // and the view Z offset (as both work in positive coordinates).
  return (nearPlane + positiveViewZ) * viewZSign;
}

// Converts a depth in view space to a froxel grid depth slice.
public float viewZToDepthSlice(
  uint depthSlices, float depthSliceDistributionExponent, float maxDistance, float nearPlane,
  float viewZ, bool invertViewZ)
{
  // Note: No invert flag needed unlike depthSliceToViewZ, can just take the absolute value to make things simpler.
  // Additionally, offset by the near plane distance similar to the inverse of this function, no need to clamp to 0
  // though as this will be done during the saturate operation later.
  const float viewZSign = invertViewZ ? -1.0f : 1.0f;
  const float positiveViewZ = viewZ * viewZSign - nearPlane;

  return pow(saturate(positiveViewZ / maxDistance), 1.0f / depthSliceDistributionExponent) * float(depthSlices);
}
