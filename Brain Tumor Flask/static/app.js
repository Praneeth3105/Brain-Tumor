const input=document.querySelector('#image'),drop=document.querySelector('#drop'),preview=document.querySelector('#local-preview'),label=document.querySelector('#filename'),form=document.querySelector('#form'),button=document.querySelector('#submit');
let objectUrl;
function selected(){const file=input.files[0];if(!file)return; label.textContent=file.name;if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=URL.createObjectURL(file);preview.src=objectUrl;preview.hidden=false;}
input.addEventListener('change',selected);
drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('drag');});
drop.addEventListener('dragleave',()=>drop.classList.remove('drag'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('drag');if(e.dataTransfer.files.length){const dt=new DataTransfer();dt.items.add(e.dataTransfer.files[0]);input.files=dt.files;selected();}});
form.addEventListener('submit',()=>{button.disabled=true;button.textContent='Analysing MRI…';});
window.addEventListener('pageshow',()=>{button.disabled=false;button.textContent='Analyse image';});
