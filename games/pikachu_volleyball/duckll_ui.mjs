// DOM-free values with the same imported names as DuckLL's real UI.
import {readFileSync} from 'node:fs';
const suite=JSON.parse(readFileSync(new URL('./assets/duckll_levels.json',import.meta.url),'utf8'));
export const PROFILES=suite.profiles;
export const SkillTypeForPlayer1Available=[...suite.serve_skills_left];
export const SkillTypeForPlayer2Available=[...suite.serve_skills_right];
export let capability;
export let delay;
export let defense;
export function configure(id) {
  const profile=PROFILES.find(p=>p.id === id);
  if(!profile) throw Error('Unknown DuckLL profile: '+id);
  capability={...profile.capability};
  delay=profile.delay;
  defense=profile.defense;
}
configure('L10');
