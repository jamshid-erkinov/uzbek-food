// The plate: rings and petals of blue Rishtan ceramics
const petals = (n, r, shape, turn = 0) => Array.from({ length: n }, (_, i) => `<g transform="rotate(${360 / n * i + turn}) translate(0 ${-r})">${shape}</g>`).join("");
$("#glaze").innerHTML = `<circle r="199" fill="#0f3a8a"/><circle r="194" fill="none" stroke="#a8471a" stroke-width="5"/><circle r="188" fill="#fff"/>
  ${petals(28, 176, '<path d="M0-10C9-2 9 8 0 14C-9 8-9-2 0-10z" fill="#12a0b7"/>')}<circle r="163" fill="#0f3a8a"/>
  ${petals(20, 147, '<path d="M0-13C12-5 10 9 0 13C-10 9-12-5 0-13z" fill="#fff"/><circle r="4" fill="#a8471a"/>')}${petals(20, 149, '<circle r="3" fill="#7fd6e3"/>', 9)}<circle r="134" fill="#fff"/>`;
const menu = $("#menu"), dish = name => DISHES[name][LANGS.indexOf(lang)];
photos({
  picture: address => { $("#photo").src = address; },
  wait: text => { menu.className = "wait"; $("#name").textContent = text; $("#what").textContent = $("#also").textContent = ""; },
  answer({ classes: [first, ...rest] }, example) {
    const [name, what] = dish(first.name);
    menu.className = "";
    $("#name").innerHTML = `${name} <small>${num(100 * first.score)}%</small>`;
    $("#what").textContent = first.score < .5 ? t("unsure") : what;
    const others = rest.filter(x => x.score >= .03).map(x => `${dish(x.name)[0]} ${num(100 * x.score)}%`).join(", ");
    $("#also").textContent = example && example.true !== first.name ? t("wrong", { name: dish(example.true)[0] }) : others ? t("also", { others }) : "";
  },
});
