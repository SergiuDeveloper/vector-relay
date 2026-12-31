// A short test of the engine: a constitution typed into a sample project and compiled into rules.
export const account = "video@vector-relay.com";
export const poster = 1.5;

const CONSTITUTION = "Keep reviews of three stars or more that complain about the service. Add a column saying whether the reviewer would come back.";
let project;

export async function setup(v) {
  const { projects } = await v.api("/api/projects");
  project = projects.find(p => p.name === "Restaurant and shop reviews");
  if (!project) throw new Error("the reviews sample project is missing on this account");
  await v.api(`/api/projects/${project.id}`, { method: "PATCH", body: JSON.stringify({ constitution: "", dql: "" }) }).catch(() => null);
  await v.go(`/app/projects/${project.id}?tab=rules`);
}

export default async function (v) {
  // 1 · title
  await v.vr("card", `<div class="brand"><div class="r">{logo}</div><div class="word r">VectorRelay</div>
    <div class="tag r">Curate datasets in <b>plain language</b>.</div></div>`);
  await v.vr("reveal", ".r", 260);
  v.say(1); await v.done(250);

  // 2 · write and compile
  await v.vr("hide"); await v.vr("show");
  v.say(2);
  await v.cue("write"); await v.vr("click", "textarea"); await v.vr("type", "textarea", CONSTITUTION, 22);
  await v.cue("compile"); await v.vr("click", { text: "Compile to DQL" });
  await v.done(0);
  await v.cut(() => v.until(`!document.body.innerText.includes("Compile a constitution or write DQL to see the tree")`));

  // 3 · the rules and the tree
  v.say(3);
  await v.cue("rules"); await v.vr("scrollTo", { text: "DQL", tag: "div.font-semibold" }, "start");
  await v.vr("caption", "Your sentences, as <b>rules you can read</b>");
  await v.cue("tree"); await v.vr("scrollTo", { text: "What will happen", tag: "div.font-semibold" }, "start");
  await v.vr("caption", "Checked <b>before anything runs</b>");
  await v.done(300); await v.vr("caption", null); await v.vr("show", false);

  // 4 · outro
  await v.vr("card", `<div class="brand"><div class="r">{logo}</div><div class="word r">VectorRelay</div>
    <div class="pills r"><span class="pill">Any Hugging Face dataset</span><span class="pill">Text, images, audio, video</span><span class="pill">Cheaper with every row</span></div>
    <div class="url r">vector-relay.com</div></div>`);
  await v.vr("reveal", ".r", 240);
  v.say(4); await v.done(2000);
}
