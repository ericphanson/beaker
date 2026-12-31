// One of the other threads of engine.js. The first message has the model, and each one after that means a run.
import { connect } from './engine.js';

let ready;
onmessage = ({ data }) => {
  if (ready) return void ready.then(help => help());
  const { module, memory, model, stack } = data;
  ready = connect(module, memory).then(engine => {
    engine.__stack_pointer.value = stack;
    return () => engine.help(model);
  });
};
