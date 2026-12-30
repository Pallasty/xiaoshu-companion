import html from './trial.html';
import { serve } from './gate.mjs';

export default {
  fetch(request, env) {
    return serve(request, env, html);
  },
};
