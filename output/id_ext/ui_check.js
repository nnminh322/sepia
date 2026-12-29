const fs=require('fs'),assert=require('assert');
const html=fs.readFileSync(__dirname+'/compare.html','utf8');
const inputs={m:{selectedIndex:0},v:{value:'new'},out:{},caption:{}};
const document={getElementById:key=>inputs[key]};
new Function('document',html.split('<script>')[1].split('</script>')[0])(document);
for(const view of ['new','seen','single','single_alias','repeat','reverse','alias']){
 for(let j=0;j<3;j++){
 inputs.m.selectedIndex=j;inputs.v.value=view;inputs.v.onchange();
 assert.equal(inputs.out.innerHTML.match(/<tr>/g).length,view.startsWith('single')?11:12);
 assert(!/NaN|undefined/.test(inputs.out.innerHTML));
 }
}
console.log('21 views checked');
