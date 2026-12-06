// A shared library that is not a Gufo plugin (no entry symbol).
extern "C" int gufo_fake_not_a_plugin(void) { return 1; }
