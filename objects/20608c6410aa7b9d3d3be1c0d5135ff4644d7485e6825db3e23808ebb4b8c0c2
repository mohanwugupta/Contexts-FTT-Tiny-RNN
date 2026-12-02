"""Opt-in O(1) optimizer accounting; all authoritative rows remain unchanged."""
from research_search.orchestration.store import Store

TRIGGERS={
'speed_step_insert':'''CREATE TRIGGER speed_step_insert AFTER INSERT ON steps BEGIN
 INSERT OR IGNORE INTO speed_jobs(job,attempted) VALUES(NEW.job,0);
 UPDATE speed_counters SET attempted=attempted+1,remaining=remaining-CASE WHEN EXISTS(
 SELECT 1 FROM update_reservations WHERE job=NEW.job AND ceiling>(SELECT attempted FROM speed_jobs WHERE job=NEW.job)) THEN 1 ELSE 0 END WHERE singleton=1;
 UPDATE speed_jobs SET attempted=attempted+1 WHERE job=NEW.job;
END''',
'speed_step_delete':'''CREATE TRIGGER speed_step_delete AFTER DELETE ON steps BEGIN
 UPDATE speed_counters SET attempted=attempted-1,remaining=remaining+CASE WHEN EXISTS(
 SELECT 1 FROM update_reservations WHERE job=OLD.job AND ceiling>=(SELECT attempted FROM speed_jobs WHERE job=OLD.job)) THEN 1 ELSE 0 END WHERE singleton=1;
 UPDATE speed_jobs SET attempted=attempted-1 WHERE job=OLD.job;
END''',
'speed_step_identity':'''CREATE TRIGGER speed_step_identity BEFORE UPDATE OF job,k ON steps WHEN NEW.job!=OLD.job OR NEW.k!=OLD.k BEGIN
 SELECT RAISE(ABORT,'Attempted update identity is immutable');
END''',
'speed_reserve_insert':'''CREATE TRIGGER speed_reserve_insert AFTER INSERT ON update_reservations BEGIN
 UPDATE speed_counters SET remaining=remaining+max(0,NEW.ceiling-coalesce((SELECT attempted FROM speed_jobs WHERE job=NEW.job),0)) WHERE singleton=1;
END''',
'speed_reserve_delete':'''CREATE TRIGGER speed_reserve_delete AFTER DELETE ON update_reservations BEGIN
 UPDATE speed_counters SET remaining=remaining-max(0,OLD.ceiling-coalesce((SELECT attempted FROM speed_jobs WHERE job=OLD.job),0)) WHERE singleton=1;
END''',
'speed_reserve_update':'''CREATE TRIGGER speed_reserve_update AFTER UPDATE OF ceiling ON update_reservations BEGIN
 UPDATE speed_counters SET remaining=remaining+max(0,NEW.ceiling-coalesce((SELECT attempted FROM speed_jobs WHERE job=NEW.job),0))-max(0,OLD.ceiling-coalesce((SELECT attempted FROM speed_jobs WHERE job=OLD.job),0)) WHERE singleton=1;
END''',
'speed_reserve_identity':'''CREATE TRIGGER speed_reserve_identity BEFORE UPDATE OF job ON update_reservations WHEN NEW.job!=OLD.job BEGIN
 SELECT RAISE(ABORT,'Reservation identity is immutable');
END'''}

class FastStore(Store):
    def __init__(self,directory,limits,*,install=False):
        super().__init__(directory,limits)
        try:
            with self.transaction():
                version=self.get('speed_accounting_version')
                if version is None:
                    if not install:raise ValueError('Explicit fast-accounting installation required')
                    self.db.execute('CREATE TABLE speed_jobs(job TEXT PRIMARY KEY,attempted INTEGER NOT NULL CHECK(attempted>=0))')
                    self.db.execute('CREATE TABLE speed_counters(singleton INTEGER PRIMARY KEY CHECK(singleton=1),attempted INTEGER NOT NULL CHECK(attempted>=0),remaining INTEGER NOT NULL CHECK(remaining>=0))')
                    self.db.execute('INSERT INTO speed_jobs SELECT job,count(*) FROM steps GROUP BY job')
                    attempted=self.db.execute('SELECT count(*) FROM steps').fetchone()[0]
                    remaining=self.db.execute('SELECT coalesce(sum(max(0,r.ceiling-coalesce(s.attempted,0))),0) FROM update_reservations r LEFT JOIN speed_jobs s ON r.job=s.job').fetchone()[0]
                    self.db.execute('INSERT INTO speed_counters VALUES(1,?,?)',(attempted,remaining))
                    for sql in TRIGGERS.values():self.db.execute(sql)
                    self.set('speed_accounting_version',1)
                elif version!=1:raise ValueError('Unsupported fast-accounting version')
                actual={r[0]:r[1] for r in self.db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name LIKE 'speed_%'")}
                if actual!=TRIGGERS:raise ValueError('Fast-accounting trigger definitions differ')
                if self.db.execute('SELECT count(*) FROM speed_counters').fetchone()[0]!=1:raise ValueError('Fast-accounting singleton missing')
        except BaseException:
            self.close();raise

    def totals(self):
        q=self.db.execute("SELECT coalesce(sum(total),0),coalesce(sum(cached),0),coalesce(sum(CASE WHEN status!='reconciled' THEN reserved ELSE 0 END),0) FROM calls").fetchone()
        c=self.db.execute("SELECT coalesce(sum(actual),0),coalesce(sum(CASE WHEN status!='reconciled' THEN reserved ELSE 0 END),0) FROM cpu").fetchone()
        count=self.db.execute('SELECT attempted,remaining FROM speed_counters WHERE singleton=1').fetchone()
        if count is None:raise ValueError('Fast-accounting counters missing')
        setup=self.get('unmetered_setup_reservation') or 0
        return dict(tokens=q[0],cached_input_tokens=q[1],reserved_tokens=q[2]+setup,unmetered_setup_reserved=setup,
                    setup_actual_tokens=self.get('setup_actual_tokens'),optimizer_steps=count[0],reserved_optimizer_steps=count[1],
                    cpu_seconds=c[0],reserved_cpu_seconds=c[1],proposals=self.db.execute('SELECT count(*) FROM nodes').fetchone()[0])

    def audit_counters(self):
        with self.transaction():
            if self.totals()!=Store.totals(self):raise ValueError('Fast-accounting audit differs from authoritative rows')
        return True
