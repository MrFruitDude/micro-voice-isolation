// Shared offsets. A network is a header and then its weights, in the order a step reads them.
.equ NET_WIDTH, 0                   // 32, 64 or 128
.equ NET_NARROW, 4                   // 1 if weights are kept in 8 bits. Only ARM on Linux asks.
.equ NET_PACKED, 4                   // 1 if weights in 8 bits lie as Intel's processors like them. Only x86-64 asks.
.equ NET_BLOCK, 8                    // What malloc gave. Only x86-64 needs it.
.equ NET_WEIGHTS, 64

// What the network remembers about one call.
.equ MEM_MAXIMUM, 0                 // float: the loudest coarse band
.equ MEM_PEAK, 16                   // 8 floats: the peak of each coarse band
.equ MEM_AVERAGE, 48                // 32 shorts: the running average of each band, times 8192
.equ MEM_STATE, 112                 // Up to 3 x 128 shorts: the last embedding, the first GRU, the second GRU
.equ MEM_SIZE, 880

// The filter for one microphone.
.equ F_NETWORK, 0
.equ F_BASIS, 8                     // 8 x 4 floats for this sample rate
.equ F_SETTINGS, 16                 // 6 floats, in this order:
.equ SET_AUDIBLE, 0                 //   weights of the two "is the caller speaking" outputs in the gate score
.equ SET_SHARE, 4
.equ SET_LOW, 8                     //   the gate is closed below `low` and fully open above `high`
.equ SET_HIGH, 12
.equ SET_RELEASE, 16                //   what remains of the gate score after each 32 ms, so word endings survive
.equ SET_MASK, 20                   //   how strongly the 8 band gains act while the gate is open, 0 to 1
.equ F_HOP, 40                      // int: samples in 32 ms
.equ F_DELAY, 44                    // int: a sample leaves at the latest this many samples after it came in
.equ F_RATE, 48                     // int: samples in a second
.equ F_FILLED, 52                   // int: samples of the next block that are here already. All from here on is the call's.
.equ F_GIVEN, 56                    // int: the next sample to give back, counted from the start of that block
.equ F_FIRST, 60                    // int: 1 until the first decision
.equ F_HOLD, 64                     // float: the gate score
.equ F_NEW, 80                      // 4 floats: the taps of the newest decision
.equ F_OLD, 96                      // 4 floats: those of the one before, where the glide starts
.equ F_MEMORY, 112
.equ F_INPUT, 992                   // SIDE + hop / 2 shorts from before the block, the block, then room to read past it
.equ SIDE, 3                        // The filter reaches 3 samples to each side.
.equ MAX_HOP, 1536
.equ LONGEST_DELAY, 48              // ms. More would need more sound from before the block.
.equ F_SIZE, 992 + 2 * (SIDE + MAX_HOP / 2 + MAX_HOP) + 34
