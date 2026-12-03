// ============================================================
// n8n Task: exam_countdown tool (JavaScript, for the n8n Code Tool)
// ------------------------------------------------------------
// This is NOT a Python program. It is pasted into an n8n Code Tool.
//
// What it does:
//   The agent gives an exam date, for example "2026-12-20".
//   The tool returns how many days are left until that date,
//   and a simple study tip based on the days left.
//
// Why a tool?  An LLM does not know TODAY's date, and it often
// makes mistakes when counting days. JavaScript knows the date
// (new Date()) and counts exactly.
//
// Steps in n8n:
//   1. Add a "Code Tool" to the AI Agent node.
//   2. Rename the node (its title) to: exam_countdown
//   3. Description : Count the days left until an exam. Input: the exam
//                    date in the format YYYY-MM-DD, for example 2026-12-20.
//   4. Language    : JavaScript
//   5. Paste the code below. Leave "Specify Input Schema" off.
// ============================================================

// n8n passes the agent's input to the Code Tool as the variable "query"
const text = String(query).trim();                    // e.g. "2026-12-20"
const match = text.match(/\d{4}-\d{2}-\d{2}/);        // find a date like 2026-12-20 inside the text
if (!match) {
  return "Error: give the exam date in the format YYYY-MM-DD, for example 2026-12-20.";
}

const exam = new Date(match[0] + "T00:00:00");        // the exam day, at midnight
const today = new Date();
today.setHours(0, 0, 0, 0);                           // today, at midnight (ignore the time)

const msPerDay = 24 * 60 * 60 * 1000;                 // milliseconds in one day
const daysLeft = Math.round((exam - today) / msPerDay);
const todayText = today.toDateString();               // e.g. "Thu Dec 03 2026"

if (isNaN(daysLeft)) {                                // e.g. "2026-13-45" is not a real date
  return "Error: that is not a valid date.";
}
if (daysLeft < 0) {
  return `Today is ${todayText}. That exam date (${match[0]}) has already passed.`;
}
if (daysLeft === 0) {
  return `Today is ${todayText}. The exam is TODAY. All the best!`;
}

// A simple tip based on how much time is left
let tip;
if (daysLeft <= 3) {
  tip = "Revise only the important topics and sleep well.";
} else if (daysLeft <= 14) {
  tip = "Make a daily revision plan and practise previous question papers.";
} else {
  tip = "You have time: study one unit every few days and keep short notes.";
}
return `Today is ${todayText}. ${daysLeft} day(s) left until the exam on ${match[0]}. Tip: ${tip}`;
