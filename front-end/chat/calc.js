// The calculator the model calls (tools.js's `calculate`, 2026-11-09; the user: "lets do calculator and unit conversion
// and timers and randompicks"): arithmetic, percentages and unit conversions worked out exactly, since the 0.8B gets
// sums wrong as it got the days until Christmas wrong. A parser of its own, not eval: the expression is the model's.
//
//   calculate('15% of 84')        -> { value: 12.6, text: '15% of 84 = 12.6' }
//   calculate('350 F to C')       -> { value: 176.67, text: '350 °F = 176.67 °C' }

// --- Units ---------------------------------------------------------------------------------------------------------

// Each kind's units: [names (lower case, the first shown), size in the kind's base unit]. Volumes are US measures
// unless named imperial; a cup is the US cup (236.6 ml).
const UNITS = {
  length: [
    [['mm', 'millimetre', 'millimeter'], 1e-3], [['cm', 'centimetre', 'centimeter'], 1e-2], [['m', 'metre', 'meter'], 1],
    [['km', 'kilometre', 'kilometer', 'kms'], 1e3], [['in', 'inch', 'inches', '"'], 0.0254], [['ft', 'foot', 'feet', "'"], 0.3048],
    [['yd', 'yard'], 0.9144], [['mi', 'mile'], 1609.344], [['nmi', 'nautical mile'], 1852], [['µm', 'um', 'micrometre', 'micrometer', 'micron'], 1e-6],
    [['nm', 'nanometre', 'nanometer'], 1e-9],
  ],
  mass: [
    [['mg', 'milligram'], 1e-6], [['g', 'gram', 'gramme'], 1e-3], [['kg', 'kilogram', 'kilo', 'kilos'], 1], [['t', 'tonne', 'metric ton'], 1e3],
    [['oz', 'ounce'], 0.028349523125], [['lb', 'lbs', 'pound'], 0.45359237], [['st', 'stone'], 6.35029318],
    [['short ton', 'us ton', 'ton'], 907.18474], [['long ton', 'imperial ton'], 1016.0469088],
  ],
  volume: [
    [['ml', 'millilitre', 'milliliter', 'cc'], 1e-3], [['cl', 'centilitre', 'centiliter'], 1e-2], [['dl', 'decilitre', 'deciliter'], 0.1],
    [['l', 'litre', 'liter', 'ltr'], 1], [['m³', 'm3', 'cubic metre', 'cubic meter'], 1e3], [['cm³', 'cm3', 'cubic centimetre', 'cubic centimeter'], 1e-3],
    [['tsp', 'teaspoon'], 0.00492892159375], [['tbsp', 'tablespoon'], 0.01478676478125], [['fl oz', 'fluid ounce', 'floz'], 0.0295735295625],
    [['cup'], 0.2365882365], [['pt', 'pint', 'us pint'], 0.473176473], [['qt', 'quart'], 0.946352946], [['gal', 'gallon', 'us gallon'], 3.785411784],
    [['imperial pint', 'uk pint'], 0.56826125], [['imperial gallon', 'uk gallon'], 4.54609], [['imperial fl oz', 'uk fl oz'], 0.0284130625],
    [['ft³', 'ft3', 'cubic foot', 'cubic feet'], 28.316846592], [['in³', 'in3', 'cubic inch', 'cubic inches'], 0.016387064],
  ],
  area: [
    [['mm²', 'mm2', 'square millimetre', 'square millimeter'], 1e-6], [['cm²', 'cm2', 'square centimetre', 'square centimeter'], 1e-4],
    [['m²', 'm2', 'sq m', 'square metre', 'square meter'], 1], [['km²', 'km2', 'square kilometre', 'square kilometer'], 1e6],
    [['ha', 'hectare'], 1e4], [['acre'], 4046.8564224], [['ft²', 'ft2', 'sq ft', 'square foot', 'square feet'], 0.09290304],
    [['in²', 'in2', 'sq in', 'square inch', 'square inches'], 0.00064516], [['yd²', 'yd2', 'sq yd', 'square yard'], 0.83612736],
    [['mi²', 'mi2', 'sq mi', 'square mile'], 2589988.110336],
  ],
  speed: [
    [['m/s', 'metres per second', 'meters per second', 'mps'], 1], [['km/h', 'kph', 'kmh', 'kmph', 'kilometres per hour', 'kilometers per hour'], 1 / 3.6],
    [['mph', 'miles per hour'], 0.44704], [['knot', 'kn', 'kt'], 1852 / 3600], [['ft/s', 'feet per second', 'fps'], 0.3048],
  ],
  time: [
    [['ms', 'millisecond'], 1e-3], [['s', 'sec', 'second', 'secs'], 1], [['min', 'minute', 'mins'], 60], [['h', 'hr', 'hour', 'hrs'], 3600],
    [['day', 'd'], 86400], [['week', 'wk'], 604800], [['month'], 2629800], [['year', 'yr'], 31557600],
  ],
  data: [
    [['bit'], 0.125], [['B', 'byte'], 1], [['KB', 'kilobyte'], 1e3], [['MB', 'megabyte'], 1e6], [['GB', 'gigabyte'], 1e9], [['TB', 'terabyte'], 1e12],
    [['KiB', 'kibibyte'], 1024], [['MiB', 'mebibyte'], 2 ** 20], [['GiB', 'gibibyte'], 2 ** 30], [['TiB', 'tebibyte'], 2 ** 40],
    [['kbit', 'kilobit'], 125], [['Mbit', 'megabit', 'mbps'], 125e3], [['Gbit', 'gigabit', 'gbps'], 125e6],
  ],
  energy: [
    [['J', 'joule'], 1], [['kJ', 'kilojoule'], 1e3], [['cal', 'calorie'], 4.184], [['kcal', 'kilocalorie', 'food calorie'], 4184],
    [['Wh', 'watt hour', 'watt-hour'], 3600], [['kWh', 'kilowatt hour', 'kilowatt-hour'], 3.6e6], [['BTU', 'btu'], 1055.05585262],
  ],
  pressure: [
    [['Pa', 'pascal'], 1], [['kPa', 'kilopascal'], 1e3], [['bar'], 1e5], [['psi'], 6894.757293168], [['atm', 'atmosphere'], 101325], [['mmHg', 'mmhg'], 133.322387415],
  ],
  power: [[['W', 'watt'], 1], [['kW', 'kilowatt'], 1e3], [['hp', 'horsepower'], 745.69987158227022]],
};
// Temperatures aren't sizes: to and from kelvin.
const TEMPS = [
  [['°C', 'c', 'celsius', 'centigrade', 'degrees c', 'degc'], (x) => x + 273.15, (k) => k - 273.15],
  [['°F', 'f', 'fahrenheit', 'degrees f', 'degf'], (x) => ((x - 32) * 5) / 9 + 273.15, (k) => ((k - 273.15) * 9) / 5 + 32],
  [['K', 'kelvin'], (x) => x, (k) => k],
];
// Fuel economy: miles per gallon is the inverse of litres per 100 km.
const FUEL = [[['mpg', 'us mpg', 'miles per gallon'], 235.214583], [['uk mpg', 'imperial mpg'], 282.480936], [['l/100km', 'l/100 km', 'litres per 100 km', 'liters per 100 km'], 1]];

const BY_NAME = new Map();
for (const [kind, list] of Object.entries(UNITS)) for (const [names, size] of list) for (const n of names) BY_NAME.set(n.toLowerCase(), { kind, size, name: names[0] });
for (const [names, from, to] of TEMPS) for (const n of names) BY_NAME.set(n.toLowerCase(), { kind: 'temperature', from, to, name: names[0] });
for (const [names, k] of FUEL) for (const n of names) BY_NAME.set(n.toLowerCase(), { kind: 'fuel', k, name: names[0] });

/** The unit `text` names ("cups", "°F", "km/h", "square feet"), or null. */
export function unitOf(text) {
  let s = String(text ?? '').trim().replace(/\s+/g, ' ');
  // Byte and bit units are told apart by case (MB, Mbit); everything else not.
  const exact = [...BY_NAME.values()].find((u) => u.kind === 'data' && u.name === s);
  if (exact) return exact;
  s = s.toLowerCase().replace(/^(us|american) (?=cup|gallon|pint|fl oz|fluid ounce|quart)/, '').replace(/^degrees? (?=celsius|fahrenheit|kelvin|c$|f$)/, '').replace(/^deg ?(?=[cf]$)/, '');
  s = s.replace(/^° ?/, '°').replace(/^°(?=[cf]$)/, '');
  if (BY_NAME.has(s)) return BY_NAME.get(s);
  // Plurals: "cups", "inches", "feet" (named), "metres".
  for (const cut of [s.replace(/es$/, ''), s.replace(/s$/, '')]) if (BY_NAME.has(cut)) return BY_NAME.get(cut);
  return null;
}

/** `value` in `from` as `to`: { value, from, to } (the units' shown names), or an error. */
export function convert(value, from, to) {
  const a = unitOf(from), b = unitOf(to);
  if (!a) return { error: `"${from}" isn't a unit this calculator knows` };
  if (!b) return { error: `"${to}" isn't a unit this calculator knows` };
  if (a.kind !== b.kind) return { error: `${a.name} (${a.kind}) can't be turned into ${b.name} (${b.kind})` };
  let out;
  if (a.kind === 'temperature') out = b.to(a.from(value));
  else if (a.kind === 'fuel') out = value === 0 ? Infinity : a.name === 'l/100km' || b.name === 'l/100km' ? (a.k * b.k) / value : (value * b.k) / a.k;
  else out = (value * a.size) / b.size;
  return { value: out, from: a.name, to: b.name };
}

// --- Arithmetic ----------------------------------------------------------------------------------------------------

const FUNCS = {
  sqrt: Math.sqrt, cbrt: Math.cbrt, abs: Math.abs, round: Math.round, floor: Math.floor, ceil: Math.ceil, exp: Math.exp,
  sin: (x) => Math.sin(x), cos: (x) => Math.cos(x), tan: (x) => Math.tan(x), asin: Math.asin, acos: Math.acos, atan: Math.atan,
  log: Math.log10, log10: Math.log10, ln: Math.log, log2: Math.log2, min: Math.min, max: Math.max,
};
const CONSTS = { pi: Math.PI, π: Math.PI, e: Math.E, tau: 2 * Math.PI };

// The words people (and the model) write for operators.
function symbols(text) {
  return String(text)
    .replace(/[×✕✖]/g, '*').replace(/[÷]/g, '/').replace(/[−–—]/g, '-').replace(/\*\*/g, '^')
    .replace(/\bmultiplied by\b|\btimes\b/gi, '*').replace(/\bdivided by\b|\bover\b/gi, '/').replace(/\bplus\b/gi, '+').replace(/\bminus\b/gi, '-')
    .replace(/\bsquared\b/gi, '^2').replace(/\bcubed\b/gi, '^3').replace(/\bsquare root of\b/gi, 'sqrt').replace(/\bcube root of\b/gi, 'cbrt')
    .replace(/\bto the power of\b/gi, '^').replace(/\bpercent\b/gi, '%').replace(/\bmodulo\b/gi, 'mod')
    // An x between numbers is a times sign ("3 x 4").
    .replace(/(\d|\))\s*x\s*(?=[\d(])/gi, '$1*')
    // A thousands comma ("1,250.50").
    .replace(/(\d),(?=\d{3}\b)/g, '$1')
    .replace(/^\s*(what is|what's|whats|calculate|compute|work out)\s+/i, '').replace(/[=?]\s*$/, '');
}

function tokens(text) {
  const out = [];
  const re = /\s*(?:(\d+\.?\d*(?:e[-+]?\d+)?|\.\d+(?:e[-+]?\d+)?)|([a-zπ]+\d*)|(\^|[-+*/%()!,]))/giy;
  let m, at = 0;
  while (at < text.length) {
    re.lastIndex = at;
    m = re.exec(text);
    if (!m) {
      if (/^\s*$/.test(text.slice(at))) break;
      throw new Error(`can't read "${text.slice(at, at + 12)}"`);
    }
    at = re.lastIndex;
    if (m[1] != null) out.push({ n: Number(m[1]) });
    else if (m[2] != null) out.push({ w: m[2].toLowerCase() });
    else out.push({ op: m[3] });
  }
  return out;
}

/** The value of an arithmetic expression ("15% of 84", "(120 - 45) / 3", "2^10", "sqrt(2)", "84 + 15%"). */
export function evaluate(text) {
  const ts = tokens(symbols(text));
  let i = 0;
  const peek = () => ts[i], isOp = (o) => ts[i]?.op === o, isWord = (w) => ts[i]?.w === w;
  const fail = (why) => {
    throw new Error(why);
  };
  // Values carry whether they were written as a percentage, for "84 + 15%" (84 and 15% of it) and "15% of 84".
  const expr = () => {
    let a = term();
    while (isOp('+') || isOp('-')) {
      const sub = ts[i++].op === '-', b = term();
      const v = b.pct ? a.v * (b.v / 100) : b.v;
      a = { v: sub ? a.v - v : a.v + v };
    }
    return a;
  };
  const term = () => {
    let a = power();
    for (;;) {
      if (isOp('*') || isWord('of')) {
        const of = isWord('of');
        i++;
        const b = power();
        a = { v: (a.pct ? a.v / 100 : a.v) * (b.pct && !of ? b.v / 100 : b.v) };
      } else if (isOp('/')) {
        i++;
        const b = power();
        a = { v: (a.pct ? a.v / 100 : a.v) / (b.pct ? b.v / 100 : b.v) };
      } else if (isWord('mod') || (isOp('%') && a.pct === undefined && (ts[i + 1]?.n != null || ts[i + 1]?.op === '('))) {
        i++;
        const b = power();
        a = { v: a.v % b.v };
      } else if (peek()?.op === '(' || peek()?.n != null || (peek()?.w && peek().w !== 'of' && peek().w !== 'mod')) {
        // Written side by side: "2(3+4)", "2pi".
        const b = power();
        a = { v: a.v * b.v };
      } else return a;
    }
  };
  const power = () => {
    const a = unary();
    if (isOp('^')) {
      i++;
      const b = power();
      return { v: Math.pow(a.pct ? a.v / 100 : a.v, b.v) };
    }
    return a;
  };
  const unary = () => {
    if (isOp('-')) {
      i++;
      const a = unary();
      return { v: -a.v, pct: a.pct };
    }
    if (isOp('+')) {
      i++;
      return unary();
    }
    return postfix();
  };
  const postfix = () => {
    let a = primary();
    for (;;) {
      if (isOp('!')) {
        i++;
        if (!Number.isInteger(a.v) || a.v < 0 || a.v > 170) fail('a factorial wants a whole number from 0 to 170');
        let f = 1;
        for (let k = 2; k <= a.v; k++) f *= k;
        a = { v: f };
      } else if (isOp('%') && !(ts[i + 1]?.n != null || ts[i + 1]?.op === '(')) {
        i++;
        a = { v: a.v, pct: true };
      } else return a;
    }
  };
  const primary = () => {
    const t = ts[i++];
    if (!t) fail('the expression ends too soon');
    if (t.n != null) return { v: t.n };
    if (t.op === '(') {
      const a = expr();
      if (!isOp(')')) fail('a bracket is not closed');
      i++;
      return { v: a.pct ? a.v / 100 : a.v };
    }
    if (t.w != null) {
      if (t.w in CONSTS) return { v: CONSTS[t.w] };
      if (t.w in FUNCS) {
        const args = [];
        if (isOp('(')) {
          i++;
          if (!isOp(')')) {
            args.push(expr().v);
            while (isOp(',')) i++, args.push(expr().v);
          }
          if (!isOp(')')) fail('a bracket is not closed');
          i++;
        } else args.push(power().v);
        return { v: FUNCS[t.w](...args) };
      }
      fail(`"${t.w}" isn't something this calculator knows`);
    }
    fail(`"${t.op}" is in the wrong place`);
  };
  const out = expr();
  if (i < ts.length) fail(`"${ts[i].op ?? ts[i].w ?? ts[i].n}" is in the wrong place`);
  return out.pct ? out.v / 100 : out.v;
}

/** A number as people read it: up to `digits` significant digits, no trailing zeros, thousands apart over 9,999. */
export function shown(x, digits = 10) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? 'not a number' : x > 0 ? 'infinity' : 'minus infinity';
  if (x !== 0 && (Math.abs(x) >= 1e15 || Math.abs(x) < 1e-6)) return x.toPrecision(digits).replace(/\.?0+e/, 'e');
  const r = Number(x.toPrecision(digits));
  return Math.abs(r) >= 1e4 ? r.toLocaleString('en-US', { maximumFractionDigits: 10 }) : String(r);
}

// "350 F to C", "2 cups in ml", "5'11\" to cm" (feet and inches), "how many ml in 2 cups".
const CONVERSION = /^\s*(?:convert\s+)?(.+?)\s+(?:to|in|into|as|in terms of|=)\s+([^=]+?)\s*\??$/i;
const HOW_MANY = /^\s*how many\s+(.+?)\s+(?:are\s+)?(?:in|is|are)\s+(.+?)\s*\??$/i;

/** The calculation `expression` asks for: { value, text } ("15% of 84 = 12.6"), or { error, text }. */
export function calculate(expression) {
  const src = String(expression ?? '').trim().replace(/\s+/g, ' ').slice(0, 200);
  if (!src) return { error: 'empty', text: 'No calculation was given.' };
  // A conversion: an amount (itself an expression) in one unit, to another.
  let conv = src.match(HOW_MANY);
  if (conv) conv = [null, conv[2], conv[1]];
  else conv = src.match(CONVERSION);
  if (conv) {
    const [, left, to] = conv;
    // Feet and inches: 5'11" or 5 ft 11 in.
    const fi = left.match(/^\s*(\d+(?:\.\d+)?)\s*(?:'|ft|feet|foot)\s*(\d+(?:\.\d+)?)\s*(?:"|in|inches|inch)?\s*$/i);
    // The amount is everything up to the unit's first letter (or ° ' "): "6 l/100km", "(2+3) km", "1.5e3 m".
    const amount = fi ? null : left.match(/^([-+()\d\s.*/^%]*?\d(?:e[-+]?\d+)?\)?)\s*([a-zµ°'"].*)$/i);
    try {
      let value, from;
      if (fi) [value, from] = [Number(fi[1]) * 12 + Number(fi[2]), 'in'];
      else if (amount && unitOf(amount[2])) [value, from] = [evaluate(amount[1]), amount[2]];
      else if (unitOf(left)) [value, from] = [1, left];
      if (from != null) {
        const c = convert(value, from, to);
        // A conversion it can't make is still the calculator's to say ("200 g to cups": mass isn't volume).
        if (c.error) return { error: c.error, units: true, text: `${src}: ${c.error}.` };
        const said = fi ? `${fi[1]} ft ${fi[2]} in` : `${shown(value)} ${c.from}`;
        // Six significant digits: a conversion's units are rounder than that anyway.
        return { value: c.value, text: `${said} = ${shown(c.value, 6)} ${c.to}${/cup|tsp|tbsp|fl oz|pint|quart|gallon/i.test(`${c.from} ${c.to}`) && !/imperial|uk/i.test(`${from} ${to}`) ? ' (US measures)' : ''}` };
      }
    } catch (e) {
      return { error: e.message, text: `${src}: ${e.message}.` };
    }
  }
  try {
    const value = evaluate(src);
    return { value, text: `${src} = ${shown(value)}` };
  } catch (e) {
    return { error: e.message, text: `${src}: ${e.message}.` };
  }
}
