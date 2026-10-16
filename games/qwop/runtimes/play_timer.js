// Presentation only: native Luxe UI text, included in the game's canvas capture.
// Display real elapsed seconds from start input to the first end render.
// The original game clock remains available only in verification metadata.
globalThis.installQWOPPlayTimer = function(game, registry) {
  if (game.playTimer) return game.playTimer;
  const Text = registry['luxe.Text'];
  const Vector = registry['phoenix.Vector'];
  const Color = registry['phoenix.Color'];
  const renderer = registry.Luxe.renderer;
  // A separate native UI layer keeps the clock above the world/floor and results.
  const batcher = renderer.create_batcher({name: 'qwop_play_timer',
    layer: Math.max(...renderer.batchers.map(b => b.layer)) + 1});
  // Use the original digit atlas without adding a font asset.
  const font = game.scoreText.text_options.font;
  for (const char of '0123456789.') {
    if (!font.info.chars.get(char.charCodeAt(0))) throw Error('Missing timer glyph: ' + char);
  }
  // Fixed screen position and dimensions: changing digit widths never resize it.
  new registry['luxe.Sprite']({name: 'qwop_play_timer_background',
    pos: new Vector(585, 379), size: new Vector(90, 30),
    batcher, depth: 0, color: new Color(0, 0, 0, 0.75)});
  const now = () => performance.now();
  const format = seconds => Math.max(0, seconds).toFixed(3);
  let startMs = null, endMs = null, gameSeconds = 0, stoppedOnRender = false;
  const labels = [368].map(y => {
    const options = {align: 1, point_size: 18, batcher, font};
    const shadow = new Text({...options, text: '', pos: new Vector(621, y + 1),
      depth: 1, color: new Color(0, 0, 0, 1)});
    const text = new Text({...options, text: '', pos: new Vector(620, y),
      depth: 2, color: new Color(1, 1, 1, 1)});
    return {shadow, text, value: null};
  });
  const snapshot = () => ({
    started: startMs !== null, stopped: endMs !== null, stoppedOnRender,
    realSeconds: startMs === null ? 0 : ((endMs ?? now()) - startMs) / 1000,
    gameSeconds: startMs === null ? 0 : gameSeconds,
    labels: labels.map(label => label.value),
  });
  const draw = () => {
    const value = snapshot();
    const text = [format(value.realSeconds)];
    labels.forEach((label, index) => {
      if (label.value !== text[index]) {
        label.text.set_text(text[index]);label.shadow.set_text(text[index]);
        label.value = text[index];
      }
    });
  };
  const start = timestamp => {
    startMs = timestamp;endMs = null;gameSeconds = 0;stoppedOnRender = false;draw();
  };
  const clear = () => {
    startMs = endMs = null;gameSeconds = 0;stoppedOnRender = false;draw();
  };
  const mousedown = game.onmousedown;
  game.onmousedown = function(...args) {
    const wasStarted = this.firstClick, timestamp = now();
    const result = mousedown.apply(this, args);
    if (!wasStarted && this.firstClick) start(timestamp);
    return result;
  };
  const reset = game.reset;
  game.reset = function(...args) {
    const timestamp = now();clear();
    // Native reset includes one update; the real clock includes that work.
    if (this.firstClick) start(timestamp);
    return reset.apply(this, args);
  };
  const prerender = game.onprerender;
  game.onprerender = function(...args) {
    const result = prerender.apply(this, args);
    if (startMs === null && this.firstClick) start(now());
    if (startMs !== null && endMs === null) gameSeconds = this.scoreTime;
    draw();return result;
  };
  const postrender = game.onpostrender;
  game.onpostrender = function(...args) {
    const result = postrender.apply(this, args);
    if (startMs !== null && endMs === null && this.gameEnded) {
      endMs = now();gameSeconds = this.scoreTime;stoppedOnRender = true;draw();
    }
    return result;
  };
  game.playTimer = {snapshot};
  draw();return game.playTimer;
};
void 0;
