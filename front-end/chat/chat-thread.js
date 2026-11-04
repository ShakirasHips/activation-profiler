// A helper thread for the chat model's threaded WebAssembly (guesser-wasm-mt.js, started by chat-model.js): the same
// module on the same shared memory, with a stack of its own, sharing each job (matrix products, a layer's heads, blocks
// of attention) with the thread that runs the model. thread_main waits for jobs and never returns.
self.onmessage = async ({ data: { module, memory, stack } }) => {
  try {
    const { exports } = await WebAssembly.instantiate(module, { env: { memory } });
    exports.__stack_pointer.value = stack;
    self.postMessage('ready');
    exports.thread_main();
  } catch (e) {
    self.postMessage(String(e?.message ?? e));
  }
};
