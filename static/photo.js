// A photo from the camera, the gallery, drag and drop or an example goes to the model.
// The page gives three functions: picture(address), wait(text) and answer(result, example).
const PHOTO = {
  en: { choose: "Take or choose a photo", no_photo: "This file does not open. Choose a JPG or PNG photo.", big: "The photo is larger than 8 MB.", example: "Example" },
  ru: { choose: "Снять или выбрать фото", no_photo: "Файл не открывается. Выберите фото JPG или PNG.", big: "Фото больше 8 МБ.", example: "Пример" },
  uz: { choose: "Rasmga olish yoki tanlash", no_photo: "Fayl ochilmadi. JPG yoki PNG rasm tanlang.", big: "Rasm 8 MB dan katta.", example: "Misol" },
};
for (const l of LANGS) Object.assign(COMMON[l], PHOTO[l]);

async function smaller(file, side = 1024) {   // the model needs little, so a phone photo is made smaller before it is sent
  const image = await createImageBitmap(file), k = Math.min(1, side / Math.max(image.width, image.height));
  const canvas = Object.assign(document.createElement("canvas"), { width: Math.max(1, Math.round(image.width * k)), height: Math.max(1, Math.round(image.height * k)) });
  const paper = canvas.getContext("2d");
  paper.fillStyle = "#fff"; paper.fillRect(0, 0, canvas.width, canvas.height);
  paper.imageSmoothingQuality = "high"; paper.drawImage(image, 0, 0, canvas.width, canvas.height);
  return new Promise(done => canvas.toBlob(done, "image/jpeg", .92));
}

function photos({ picture, wait, answer }) {
  let turn = 0, last = null, url, examples;
  const buttons = () => $$("#try button");
  async function look(blob, example) {
    const mine = ++turn, say = text => { if (mine === turn) wait(text); };
    last = null;
    buttons().forEach((b, i) => b.setAttribute("aria-pressed", examples[i] === example));
    try {
      if (!example) blob = await smaller(await blob).catch(() => { throw new Error("no_photo"); });
      else blob = await blob;
      if (mine !== turn) return;
      URL.revokeObjectURL(url); url = URL.createObjectURL(blob); picture(url);
      const result = await ask("api/predict", blob, say);
      if (mine === turn) answer(...(last = [result, example]));
    } catch (e) { say(problem(e)); }
  }
  const pick = i => look(fetch(examples[i].file).then(r => r.blob()), examples[i]);
  const take = files => { if (files?.[0]) look(files[0]); };
  $("#file").onchange = e => { take(e.target.files); e.target.value = ""; };
  $("#try").onclick = e => { const i = buttons().indexOf(e.target.closest("button")); if (i >= 0) pick(i); };
  addEventListener("dragover", e => e.preventDefault());
  addEventListener("drop", e => { e.preventDefault(); take(e.dataTransfer.files); });
  addEventListener("paste", e => take(e.clipboardData.files));
  start(report => {
    if (examples) { if (last) answer(...last); return; }
    examples = report.examples;
    $("#try").innerHTML = examples.map((x, i) => `<button type="button"><img src="${x.file}" alt="${t("example")} ${i + 1}"></button>`).join("");
    pick(0);
  });
}
