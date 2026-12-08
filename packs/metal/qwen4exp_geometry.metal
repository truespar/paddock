// Each model owns a separately compiled library. These constants specialize
// loop bounds and packed-address arithmetic without process-global switches.
#ifdef PADDOCK_QWEN4_MOE
constant uint Q4_WIDTH=2048, Q4_WIDE=8192, Q4_LOW=256;
constant uint Q4_HEADS=16, Q4_GQA=8, Q4_QUERY=4096;
constant uint Q4_VHEADS=32, Q4_CONV=8192;
constant uint Q4_EXPERTS=256, Q4_ACTIVE=8, Q4_FF=512, Q4_GROUP=64;
#else
constant uint Q4_WIDTH=2560, Q4_WIDE=10240, Q4_LOW=320;
constant uint Q4_HEADS=24, Q4_GQA=12, Q4_QUERY=6144;
constant uint Q4_VHEADS=48, Q4_CONV=10240;
constant uint Q4_EXPERTS=512, Q4_ACTIVE=10, Q4_FF=640, Q4_GROUP=32;
#endif
