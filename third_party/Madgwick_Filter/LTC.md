# LTC dependency

Blake Johnson, [Madgwick_Filter](https://github.com/bjohnsonfl/Madgwick_Filter), MIT. See License.md.
The C and header files were retrieved from the GitHub master file views.
Whitespace differs from the upstream raw files. An exact commit ID was unavailable.
The imported C source SHA-256 is 12FAA0D3A6BD051873F8F5BC2EF841CD7DC366AEAFA6D9A7263607A502322D02.
The imported header SHA-256 is B9C072A665CF2ACB05AEA6AE24A66F9708BAB0BFDC9842736280E4507244CDA7.

Build_RC9_Madgwick.cmd builds the separate bridge with MSVC x64.
It defines DELTA_T as 0.005 s and supplies BETA at runtime.
The bridge loads and saves the wxyz quaternion around each call to imu_filter.
The Python lock serializes access to shared state. Invalid normalization stops the replay.
Run_RC9_D5D_Madgwick.cmd uses beta 0.005, selected on the same forest segment.
It requires the existing LTC data, cached visual pairs and previous control results.
