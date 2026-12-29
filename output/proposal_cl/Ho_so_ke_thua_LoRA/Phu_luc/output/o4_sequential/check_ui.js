const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('compare.html','utf8');
assert(!html.includes('/*DATA*/'));
const els=Object.fromEntries([...html.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{addEventListener(name,fn){this[name]=fn}}]));
Object.assign(els.variant,{value:'residual'});
Object.assign(els.reference,{value:'pool'});
Object.assign(els.seed,{value:'mean'});
Object.assign(els.stage,{value:'15'});
const ctx={document:{getElementById:id=>els[id]}};
vm.createContext(ctx);
vm.runInContext(html.split('<script>')[1].split('</script>')[0],ctx);
let checks=0;
for (const seed of ['mean','7','27','47']) for(const ref of ['lora','pool','history','base']) for(const variant of ['residual','linear','scores','fixed']){
  els.seed.value=seed;els.reference.value=ref;els.variant.value=variant;
  els.seed.change();els.reference.change();els.variant.change();
  assert.equal(new Set([...els.rows.innerHTML.matchAll(/data-name="([a-z0-9]+)"/g)].map(m=>m[1])).size,14);
  for(let i=1;i<=15;i++){
    els.stage.value=String(i);els.stage.input();
    assert(!/NaN|Infinity|undefined/.test(JSON.stringify(els)));
    assert.equal(els.atstep.textContent.split('·').length,i);
    assert(els.current.textContent.includes('Bước '+i+' / 15'));
    checks++;
  }
}
console.log('Verified',checks,'dashboard states.');
