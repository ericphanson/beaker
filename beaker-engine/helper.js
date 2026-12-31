// One of the other threads of engine.js. It gets a message when a model is opened, before each run, and when it is closed.
import { connect } from './engine.js';

const models = new Map();
let last = Promise.resolve(); // One message after the other, although opening a model takes a moment

onmessage = ({ data: { id, module, memory, model, stack, isClosed } }) => {
  last = last.then(async () => {
    if (module) {
      const engine = await connect(module, memory);
      engine.__stack_pointer.value = stack;
      models.set(id, () => engine.help(model));
    } else if (isClosed) {
      models.delete(id);
    } else {
      models.get(id)();
    }
  });
};
