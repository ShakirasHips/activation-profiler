// What the model is told when its reply is to be a picture (documents.js's svg kind; the user: "can we add 2d
// images?"): the worker adds it to the question, and the drawing package's training requests carry it word for word
// (scripts/svg_data.mjs), so the package learns what the chat will ask.

/** The note added to a picture request (`revise`: a follow-up that redraws the one before). */
export const pictureNote = (revise = false) => `\n\n(${revise ? 'Draw the whole picture again with this change' : 'Draw it'} as one SVG image in a \`\`\`svg code block: a single <svg> with xmlns="http://www.w3.org/2000/svg" and a viewBox such as "0 0 400 300", made of simple shapes (rect, circle, ellipse, polygon, path) with solid fill colours and each path a few points long, the background first and the details last. No text in it unless asked, no scripts, and nothing outside the code block: this reply is shown as the picture.)`;
