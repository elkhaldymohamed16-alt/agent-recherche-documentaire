"use strict";
// Exécuter avec playwright-core et un navigateur Chromium dans un profil isolé.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");
(async()=>{
  const [url,executablePath] = process.argv.slice(2);
  const browser = await chromium.launch({executablePath,headless:true});
  try {
    for (const width of [1280,375]) {
      const ctx=await browser.newContext({viewport:{width,height:width===375?760:820}});
      const page=await ctx.newPage();
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.setDefaultTimeout(10000);
      const click=s=>page.locator(s).first().click();
      async function menu(){
        if (!await page.isVisible("aside")) await click("#toggle");
      }
      async function ask(q){
        await page.fill("#question",q);
        const response=page.waitForResponse(r=>r.url()===url+"/ask");
        await page.press("#question","Enter");
        assert.equal((await response).status(),200);
        await page.waitForFunction(()=>current === null);
        assert.equal(await page.locator("#warning:visible").count(),0);
      }
      await page.goto(url);
      await page.waitForFunction(()=>ready);
      assert.equal(await page.locator(".entry").count(),0);
      await ask("Quelle autorité supervise la loi 09-08 au Maroc ?");
      await page.waitForSelector("summary");
      assert.match(await page.innerText("#chat"),/CNDP/);
      const title=await page.textContent(".open");
      assert.match(title,/09-08/);
      await ask("Quels sont les trois artefacts à versionner dans une application IA ?");
      assert.equal(await page.locator(".entry").count(),1);
      assert.equal(await page.textContent(".open"),title);
      await click("#reset");
      assert.equal(await page.locator("article").count(),0);
      await page.selectOption("#mode","tfidf");
      await ask("Quelle est la météo prévue demain à Casablanca ?");
      await page.waitForFunction(()=>document.querySelectorAll(".entry").length===2);
      assert.match(await page.innerText("#chat"),/pas trouvé/);
      await page.reload();
      await page.waitForSelector(".reply");
      assert.equal(await page.inputValue("#mode"),"tfidf");
      await menu();
      await page.locator(".open").last().click();
      assert.equal(await page.locator(".user").count(),2);
      await click("summary");
      assert.match(await page.innerText("#chat"),/03-conformite/);
      await menu();
      if (process.env.ATLAS_SHOT) await page.screenshot({path:process.env.ATLAS_SHOT+width+".png"});
      await click(".trash");
      await click("#cancel");
      assert.equal(await page.locator(".entry").count(),2);
      await click(".trash");
      await click("#remove");
      await page.waitForFunction(()=>document.querySelectorAll(".entry").length===1);
      assert.equal(await page.locator(".user").count(),2);
      await page.reload();
      await page.waitForSelector(".reply");
      assert.equal(await page.locator(".entry").count(),1);
      await menu();
      await click(".trash");
      await click("#remove");
      await page.waitForSelector("#intro");
      await page.reload();
      await page.waitForFunction(()=>ready);
      assert.equal(await page.locator(".entry").count(),0);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
      assert.deepEqual(errors,[]);
      await ctx.close();
      console.log("OK "+width+"px · API, titre, reprise, IndexedDB, annulation et suppression");
    }
  } finally {await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
