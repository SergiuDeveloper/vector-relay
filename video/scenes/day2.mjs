// Day 2 of the daily posts: how one sentence becomes DQL rules you can read and check before a row runs. Filmed on the
// live site with the video account's own Amazon reviews project (created here the first time).
export const account = "video@vector-relay.com";
export const poster = 1.5;

const NAME = "Amazon reviews";
const DATASET = "yassiracharki/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes";
const CONSTITUTION = "Keep reviews of at least 4 stars where the reviewer would recommend the product to a friend, and add a column with the kind of product being reviewed (book, music, movie, electronics, or other).";
const OPENING = `<h2 class="r">One sentence, <span>rules you can read.</span></h2>
    <p class="r">How VectorRelay turns plain language into a program.</p>`;
let project;

// set a textarea's value the way React sees it
const setDql = (v, text) => v.js(`(() => { const e = document.querySelectorAll("textarea")[1];
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(e, ${JSON.stringify(text)});
  e.dispatchEvent(new Event("input", { bubbles: true })); return true; })()`);

export async function setup(v) {
  let { projects } = await v.api("/api/projects");
  project = projects.find(p => p.name === NAME);
  if (!project) {
    project = (await v.api("/api/projects", { method: "POST", body: JSON.stringify({ name: NAME, description: "", dataset: DATASET, split: "train", max_rows: 1000 }) })).project;
    if (!project?.id) throw new Error("could not create the project");
  }
  await v.until(`fetch("/api/projects/${project.id}").then(r => r.json()).then(d => d.project.status === "ready")`, 180e3);
  await v.api(`/api/projects/${project.id}`, { method: "PATCH", body: JSON.stringify({ constitution: "", dql: "" }) });
  await v.go(`/app/projects/${project.id}?tab=rules`);
  await v.sleep(800);
  await v.vr("card", OPENING);
  await v.vr("reveal", ".r", 0);
  await v.sleep(900);
}

export default async function (v) {
  // 1 · the question
  v.say(1); await v.done(200);

  // 2 · write and compile
  await v.vr("hide"); await v.vr("show");
  v.say(2);
  await v.cue("amazon"); await v.vr("caption", "Amazon reviews, from the <b>Hugging Face Hub</b>");
  await v.cue("write"); await v.vr("caption", null);
  await v.vr("click", "textarea"); await v.vr("type", "textarea", CONSTITUTION, 18);
  await v.cue("compile"); await v.vr("click", { text: "Compile to DQL" });
  await v.done(0);
  await v.cut(() => v.until(`document.querySelectorAll("textarea")[1]?.value.includes("FILTER") && document.body.innerText.includes("The program is valid")`, 240e3));
  const dql = await v.js(`document.querySelectorAll("textarea")[1].value`);

  // 3 · the rules, one by one
  await v.vr("scrollTo", { text: "DQL", tag: "div.font-semibold" }, "start");
  v.say(3);

  await v.cue("plain"); await v.vr("caption", "<b>At least 4 stars</b>: plain code");
  await v.cue("judgment"); await v.vr("caption", "<b>Would recommend it to a friend</b>: a judgment call");
  await v.cue("category"); await v.vr("caption", "A new column: <b>one of five kinds</b>");
  await v.done(200); await v.vr("caption", null); await v.vr("clearHighlights");

  // 4 · checked before anything runs: a wrong column name, caught at once, then put back
  v.say(4);
  await v.cue("name");
  const wrong = dql.includes("{class_index}") ? dql.replace("{class_index}", "{stars}") : dql.replace(/\{[a-z_]+\}/, "{stars}");
  await setDql(v, wrong);
  await v.cue("caught"); await v.vr("caption", "<b>{stars}</b> isn't a column: caught before a row runs");
  await v.done(500);
  await setDql(v, dql); await v.sleep(700); await v.vr("caption", null);

  // 5 · the tree
  v.say(5);
  await v.vr("scrollTo", { text: "What will happen", tag: "div.font-semibold" }, "start");
  await v.cue("tree"); await v.vr("caption", "<b>What will happen</b>, before it happens");
  await v.done(300); await v.vr("caption", null); await v.vr("show", false);

  // 6 · outro
  await v.vr("card", `<div class="brand"><div class="r">{logo}</div><div class="word r">VectorRelay</div>
    <div class="pills r"><span class="pill">Plain language in</span><span class="pill">Rules you can read</span><span class="pill">Checked before it runs</span></div>
    <div class="url r">vector-relay.com</div></div>`);
  await v.vr("reveal", ".r", 240);
  v.say(6); await v.done(2000);
}
