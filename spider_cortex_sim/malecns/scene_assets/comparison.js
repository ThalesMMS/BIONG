(() => {
  const el = id => document.getElementById(id);
  const panels = ["A", "B"].map(name => {
    const panel = document.createElement("article");
    panel.innerHTML = '<h2></h2><canvas></canvas><div class="neurons"></div><div class="reading"></div>';
    document.querySelector("main").append(panel);
    return {name, panel, bars: panel.querySelector(".neurons")};
  });
  let data, timer, generation = 0;
  const time = el("time");
  function pause() {
    clearInterval(timer);
    timer = null;
    el("play").textContent = "Reproduzir";
  }
  function draw() {
    const t = Number(time.value);
    el("tick").textContent = "Passo " + t;
    el("branch").disabled = t >= data.right.length;
    panels.forEach(({panel, name, bars, world}, side) => {
      const frames = side ? data.right : data.left;
      const f = frames[Math.min(t, frames.length-1)];
      const id = data.metadata.policies[side].readout_sha256.slice(0,8);
      panel.querySelector("h2").textContent = name+" · "+id+(f.active?" · intervenção":"")+
        (t >= frames.length ? " · encerrado em "+f.tick : "");
      world?.apply(f, {runtime: {episode: generation}});
      f.activity.forEach((v, i) => {
        const bar = bars.children[i];
        bar.style.height = Math.min(100, Math.abs(v)*100)+"%";
        bar.title = data.metadata.body_ids[i]+" · "+v;
      });
      const top = f.activity.reduce((best,v,i) => Math.abs(v)>Math.abs(f.activity[best]) ? i : best, 0);
      const pct = v => Math.round(v*100)+"%";
      const events = [f.ate && "refeição", f.death && "morte", f.sleep, f.predators[0]?.mode].filter(Boolean);
      panel.querySelector(".reading").textContent = [
        "Preferida "+f.preference+"   →   Executada "+f.action+"   ·   ("+f.spider.x+", "+f.spider.y+")",
        "Saúde "+pct(f.health)+"   ·   Fome "+pct(f.hunger)+"   ·   Fadiga "+pct(f.fatigue),
        "Refeições "+f.meals+"   ·   Contatos "+f.contacts+"   ·   "+events.join(" · "),
        "Maior atividade   #"+data.metadata.body_ids[top]+"   "+f.activity[top].toFixed(3)
      ].join("\n");
    });
  }
  function init() {
    for (const a of data.metadata.actions) el("choice").add(new Option(a,a));
    for (const item of panels) {
      try { item.world = createEcologyScene(item.panel.querySelector("canvas"),data.map); }
      catch { item.panel.querySelector("canvas").replaceWith("3D indisponível · verifique WebGL e a conexão"); }
      for (const id of data.metadata.body_ids) {
        const bar = document.createElement("i");
        bar.onclick = () => {
          el("mode").value = "mute"; el("mode").onchange();
          el("ids").value = [el("ids").value, id].filter(Boolean).join(",");
        };
        item.bars.append(bar);
      }
    }
  }
  async function load(command) {
    pause();
    el("status").textContent = "Simulando…";
    const controls = [...document.querySelectorAll("button,input,select")];
    controls.forEach(b => b.disabled = true);
    try {
      const result = await fetch("/api/compare",{method:"POST",headers:{"Content-Type":"application/json",
        "X-Session-Token":TOKEN},body:JSON.stringify(command)});
      const packet = await result.json();
      if (!result.ok) throw Error(packet.error);
      const first = !data;
      data = packet;
      generation++;
      if (first) init();
      time.max = Math.max(data.left.length,data.right.length)-1;
      const b = data.metadata.intervention;
      el("status").textContent = "Seed "+data.metadata.world.seed+" · A "+data.left.length+" passos · B "+
        data.right.length+" passos"+(b.duration?" · B no intervalo "+b.tick+"–"+(b.tick+b.duration-1)+
        " · "+(b.action || "IDs "+b.bodies.join(", ")):" · Sem intervenção");
    } catch (e) { el("status").textContent = e.message; }
    finally {
      controls.forEach(b => b.disabled = !data);
      if (data) {
        el("jump").disabled = data.divergence === null;
        el("jump").textContent = data.divergence === null ? "Sem divergência de ações" : "Divergência no passo "+data.divergence;
        draw();
      }
    }
  }
  time.oninput = () => {pause(); draw();};
  el("step").onclick = () => {pause(); time.stepUp(); draw();};
  el("jump").onclick = () => {pause(); time.value = data.divergence; draw();};
  el("play").onclick = () => {
    if (timer) return pause();
    if (time.value === time.max) time.value = 0;
    el("play").textContent = "Pausar";
    timer = setInterval(() => {time.stepUp(); draw(); if(time.value === time.max) pause();},250);
  };
  el("mode").onchange = () => {
    el("choice").hidden = el("mode").value !== "action";
    el("silence").hidden = !el("choice").hidden;
  };
  el("branch").onclick = () => load({tick:Number(time.value), ...(el("mode").value === "action" ?
    {action:el("choice").value} : {bodies:el("ids").value.split(",").map(Number), duration:Number(el("duration").value)})});
  el("restore").onclick = () => load({});
  el("export").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
    link.download = "biong-comparison.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
  };
  load({});
})();
