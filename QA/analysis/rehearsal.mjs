// Run from the public app directory via node --input-type=module.
import { PGlite } from "@electric-sql/pglite";
import { readFileSync, readdirSync } from "node:fs";
import { createInterface } from "node:readline";

const db = new PGlite();
try {
  await db.exec(`
    create role anon;
    create role authenticated;
    create role service_role bypassrls;
    create schema auth;
    create table auth.users(id uuid primary key);
    create function auth.uid() returns uuid language sql as
      $$ select current_setting('test.uid')::uuid $$;
  `);
  for (const n of [1,2,4,11,20,21,22,23,25,26,27,36,37,38,39,40,41]) {
    const file = readdirSync("migrations").find(f => f.startsWith(String(n).padStart(4,"0")+"_"));
    let sql = readFileSync("migrations/"+file,"utf8");
    // No pgvector in this fixture. Keep the real feedback and job result definitions.
    if (n===2) sql = sql.slice(sql.indexOf("alter table public.preferences"),sql.indexOf("-- ---------- 6."));
    await db.exec(sql);
  }
  for await (const line of createInterface({input:process.stdin})) {
    const [sql,args,owner] = JSON.parse(line);
    try {
      const rows = await db.transaction(async tx => {
        if (owner) {
          await tx.query("select set_config('test.uid',$1,true)",[owner]);
          await tx.exec("set local role authenticated");
        }
        return (await tx.query(sql,args)).rows;
      });
      console.log(JSON.stringify({rows},(_,v)=>typeof v==="bigint"?Number(v):v));
    } catch (error) {
      console.log(JSON.stringify({error:error.message}));
    }
  }
} catch (error) {
  console.error(error.message);
  process.exitCode=1;
} finally {
  await db.close();
}
