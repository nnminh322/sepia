const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('compare.html','utf8');
const lookup=Object.fromEntries([...html.matchAll(/id="([a-z]+)"/g)].map(m=>[m[1],{addEventListener(name,fn){this[name]=fn}}]));
const script=html.split('<script>')[1].split('</script>')[0];
let total=0;
for(const src of ['old7','old43','greedy7','base'])for(const variant of ['L3','linear','scores'])for(const seed of ['all','7','27','47']){
  lookup.source.value=src;lookup.variant.value=variant;lookup.seed.value=seed;
  vm.runInNewContext(script,{document:{getElementById:id=>lookup[id]}});
  const targets=[...lookup.rows.innerHTML.matchAll(/data-name="([a-z0-9]+)"/g)].map(m=>m[1]);
  assert.equal(new Set(targets).size,14);
  for(const name of targets){
    lookup.rows.click({target:{closest(){return {dataset:{name}}}}});
    assert.equal(lookup.details.innerHTML.split('<tr>').length-1,4);
    assert(!/NaN|Infinity|undefined/.test(JSON.stringify(lookup)));
    total++;
  }
}
console.log('Checked',total,'interactive selections');
