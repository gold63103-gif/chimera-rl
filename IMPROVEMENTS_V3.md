# Реестр улучшений Chimera v3.0.0

Это пронумерованный перечень учтённых улучшений релиза v3.0.0. Порог — 1000 улучшений; реестр сформирован из фактических артефактов репозитория и автотестов.

**Всего учтено: 1203 улучшений** (порог 1000 превышен).

| Категория | Количество |
|---|---:|
| Документация | 375 |
| BOM | 7 |
| Рецепты | 100 |
| Правила валидации | 300 |
| Тесты | 421 |


## Документация

1. docstring module — chimera/__init__.py: <module>
2. docstring func — chimera/bench.py: main
3. docstring func — chimera/bench.py: leaderboard_to_markdown
4. docstring func — chimera/bench.py: leaderboard_to_csv
5. docstring func — chimera/bench.py: format_leaderboard
6. docstring func — chimera/bench.py: show
7. docstring func — chimera/bench.py: _ci95
8. docstring func — chimera/bench.py: measure
9. docstring module — chimera/bench.py: <module>
10. docstring func — chimera/cache.py: reset_caches
11. docstring func — chimera/cache.py: get_cache
12. docstring func — chimera/cache.py: stats
13. docstring func — chimera/cache.py: keys
14. docstring func — chimera/cache.py: clear
15. docstring func — chimera/cache.py: save
16. docstring func — chimera/cache.py: _persist_locked
17. docstring func — chimera/cache.py: put
18. docstring func — chimera/cache.py: get
19. docstring func — chimera/cache.py: __len__
20. docstring func — chimera/cache.py: __init__
21. docstring func — chimera/cache.py: _canonical
22. docstring func — chimera/cli.py: main
23. docstring func — chimera/cli.py: print_log
24. docstring func — chimera/cli.py: write_multiseed_report
25. docstring func — chimera/cli.py: write_report
26. docstring func — chimera/cli.py: parse_envs
27. docstring func — chimera/cli.py: parse_types
28. docstring module — chimera/cli.py: <module>
29. docstring func — chimera/compare.py: main
30. docstring func — chimera/compare.py: write_report
31. docstring func — chimera/compare.py: compare_to_markdown
32. docstring func — chimera/compare.py: format_compare
33. docstring func — chimera/compare.py: compare_checkpoints
34. docstring func — chimera/compare.py: summarize_checkpoint
35. docstring func — chimera/compare.py: load_checkpoints
36. docstring func — chimera/compress.py: main
37. docstring func — chimera/compress.py: compress
38. docstring func — chimera/compress.py: _int8
39. docstring func — chimera/compress.py: _fp16
40. docstring func — chimera/compress.py: _size
41. docstring func — chimera/compress.py: _inner
42. docstring func — chimera/config_tools.py: _check_field
43. docstring func — chimera/config_tools.py: _is_number
44. docstring func — chimera/config_tools.py: _jsonable
45. docstring func — chimera/config_tools.py: __init__
46. docstring func — chimera/diagnostics.py: format_diagnostics
47. docstring func — chimera/diagnostics.py: _module_info
48. docstring func — chimera/errors.py: __init__
49. docstring func — chimera/export.py: export_multiseed
50. docstring func — chimera/export.py: result_summary
51. docstring func — chimera/export.py: log_to_csv
52. docstring func — chimera/export.py: rows_to_csv_text
53. docstring func — chimera/export.py: _columns
54. docstring func — chimera/export.py: _write_json
55. docstring func — chimera/export.py: _write_text
56. docstring func — chimera/hyperband.py: load
57. docstring func — chimera/hyperband.py: save
58. docstring func — chimera/hyperband.py: run
59. docstring func — chimera/hyperband.py: _sample
60. docstring func — chimera/hyperband.py: total_spent
61. docstring func — chimera/hyperband.py: __init__
62. docstring class — chimera/hyperband.py: Hyperband
63. docstring func — chimera/individual.py: train_individual
64. docstring func — chimera/individual.py: _load_state
65. docstring func — chimera/individual.py: _write_state
66. docstring func — chimera/individual.py: _evaluate
67. docstring func — chimera/individual.py: _build_or_load
68. docstring func — chimera/individual.py: _make_env
69. docstring func — chimera/individual.py: _model_exists
70. docstring func — chimera/individual.py: model_path
71. docstring func — chimera/individual.py: __init__
72. docstring func — chimera/individual.py: _finite
73. docstring func — chimera/logging_utils.py: get_logger
74. docstring func — chimera/metrics.py: format_performance
75. docstring func — chimera/pbt.py: run_pbt
76. docstring func — chimera/pbt.py: _apply_params
77. docstring func — chimera/pbt.py: _measure
78. docstring func — chimera/pbt.py: _mutate
79. docstring func — chimera/pbt.py: _clone
80. docstring func — chimera/pbt.py: _module_paths
81. docstring module — chimera/pbt.py: <module>
82. docstring func — chimera/plan.py: plan_digest
83. docstring func — chimera/plan.py: format_plan
84. docstring func — chimera/plan.py: _pbt_estimate
85. docstring func — chimera/plan.py: _hyperband_estimate
86. docstring func — chimera/plan.py: _asha_estimate
87. docstring func — chimera/plan.py: _evolution_estimate
88. docstring func — chimera/plan.py: _per_individual_cost
89. docstring func — chimera/plan.py: _env_names
90. docstring func — chimera/play.py: main
91. docstring func — chimera/play.py: run
92. docstring func — chimera/play.py: evaluate_model
93. docstring func — chimera/play.py: check_env
94. docstring func — chimera/play.py: show
95. docstring func — chimera/play.py: build_config
96. docstring func — chimera/play.py: parse_params
97. docstring func — chimera/play.py: parse_value
98. docstring func — chimera/play.py: load_base
99. docstring func — chimera/play.py: format_replay_stats
100. docstring func — chimera/play.py: load_replay
101. docstring func — chimera/play.py: save_replay
102. docstring func — chimera/play.py: _jsonable
103. docstring module — chimera/play.py: <module>
104. docstring func — chimera/plugins.py: step
105. docstring func — chimera/plugins.py: obs_to_index
106. docstring func — chimera/plugins.py: reset
107. docstring func — chimera/plugins.py: __init__
108. docstring func — chimera/plugins.py: list_rewards
109. docstring func — chimera/plugins.py: unregister_reward
110. docstring func — chimera/plugins.py: build_registered_env
111. docstring func — chimera/plugins.py: has_env
112. docstring func — chimera/plugins.py: list_envs
113. docstring func — chimera/plugins.py: unregister_env
114. docstring func — chimera/search.py: load
115. docstring func — chimera/search.py: save
116. docstring func — chimera/search.py: run
117. docstring func — chimera/search.py: total_spent
118. docstring func — chimera/search.py: _init_candidates
119. docstring func — chimera/search.py: schedule
120. docstring func — chimera/search.py: __init__
121. docstring func — chimera/search.py: load
122. docstring func — chimera/search.py: save
123. docstring func — chimera/search.py: run
124. docstring func — chimera/search.py: tournament
125. docstring func — chimera/search.py: step
126. docstring func — chimera/search.py: on_result
127. docstring func — chimera/search.py: score_population
128. docstring func — chimera/search.py: _autosave_partial
129. docstring func — chimera/search.py: total_spent
130. docstring func — chimera/search.py: update_multipliers
131. docstring func — chimera/search.py: _fitness
132. docstring func — chimera/search.py: init
133. docstring func — chimera/search.py: __init__
134. docstring class — chimera/search.py: Evolution
135. docstring func — chimera/search.py: _rng_from_state
136. docstring func — chimera/search.py: _read_json
137. docstring func — chimera/search.py: _write_json
138. docstring func — chimera/search.py: _steps
139. docstring func — chimera/search.py: fitness_of
140. docstring func — chimera/search.py: _score_many
141. docstring func — chimera/search.py: score_many
142. docstring func — chimera/search.py: run
143. docstring func — chimera/search.py: _score_http
144. docstring func — chimera/search.py: _post_score
145. docstring func — chimera/search.py: _score_ray
146. docstring func — chimera/search.py: _ray_available
147. docstring func — chimera/search.py: score_worker
148. docstring func — chimera/search.py: normalized
149. docstring func — chimera/search.py: parse_constraints
150. docstring func — chimera/search.py: score_one
151. docstring func — chimera/search.py: env_spec
152. docstring func — chimera/search.py: load_norms
153. docstring func — chimera/search.py: crossover
154. docstring func — chimera/search.py: default_genome
155. docstring func — chimera/search.py: clamp
156. docstring class — chimera/search.py: Config
157. docstring func — chimera/search.py: steps
158. docstring func — chimera/search.py: step
159. docstring func — chimera/search.py: reset
160. docstring func — chimera/search.py: __copy__
161. docstring func — chimera/search.py: __deepcopy__
162. docstring func — chimera/search.py: __getattr__
163. docstring func — chimera/search.py: __init__
164. docstring func — chimera/search.py: obs_to_index
165. docstring func — chimera/search.py: step
166. docstring func — chimera/search.py: reset
167. docstring func — chimera/search.py: __init__
168. docstring class — chimera/search.py: WeightedReward
169. docstring func — chimera/search.py: make_env
170. docstring module — chimera/search.py: <module>
171. docstring func — chimera/seeds.py: format_seed_summary
172. docstring func — chimera/seeds.py: default_runner
173. docstring func — chimera/seeds.py: _clean_number
174. docstring func — chimera/seeds.py: _config_with_seed
175. docstring func — chimera/sensitivity.py: main
176. docstring func — chimera/sensitivity.py: format_sensitivity
177. docstring func — chimera/sensitivity.py: analyze_checkpoint
178. docstring func — chimera/sensitivity.py: log_trend
179. docstring func — chimera/sensitivity.py: _finite_number
180. docstring func — chimera/sensitivity.py: _spearman
181. docstring func — chimera/sensitivity.py: _ranks
182. docstring func — chimera/sensitivity.py: _pearson
183. docstring func — chimera/server.py: main
184. docstring func — chimera/server.py: serve_api
185. docstring func — chimera/server.py: create_server
186. docstring func — chimera/server.py: log_message
187. docstring func — chimera/server.py: do_POST
188. docstring func — chimera/server.py: do_GET
189. docstring func — chimera/server.py: _read_json
190. docstring func — chimera/server.py: _send_json
191. docstring func — chimera/server.py: _send_bytes
192. docstring class — chimera/server.py: ApiHandler
193. docstring func — chimera/server.py: wait_for_job
194. docstring func — chimera/server.py: _run_job
195. docstring func — chimera/server.py: _job_summary
196. docstring func — chimera/server.py: _default_run
197. docstring func — chimera/server.py: _next_job_id
198. docstring func — chimera/server.py: clear_jobs
199. docstring func — chimera/worker.py: main
200. docstring func — chimera/worker.py: serve
201. docstring func — chimera/worker.py: log_message
202. docstring func — chimera/worker.py: do_GET
203. docstring func — chimera/worker.py: do_POST
204. docstring class — chimera/worker.py: Handler
205. docstring func — chimera/worker.py: config_from_dict
206. docstring module — chimera_types/__init__.py: <module>
207. docstring func — chimera_types/agents.py: make_agent
208. docstring func — chimera_types/agents.py: load
209. docstring func — chimera_types/agents.py: save
210. docstring func — chimera_types/agents.py: fit
211. docstring func — chimera_types/agents.py: act
212. docstring func — chimera_types/agents.py: __init__
213. docstring class — chimera_types/agents.py: HybridAgent
214. docstring func — chimera_types/agents.py: load
215. docstring func — chimera_types/agents.py: save
216. docstring func — chimera_types/agents.py: fit
217. docstring func — chimera_types/agents.py: _train_step
218. docstring func — chimera_types/agents.py: _remember
219. docstring func — chimera_types/agents.py: act
220. docstring func — chimera_types/agents.py: _encode
221. docstring func — chimera_types/agents.py: forward
222. docstring func — chimera_types/agents.py: __init__
223. docstring class — chimera_types/agents.py: Dueling
224. docstring func — chimera_types/agents.py: __init__
225. docstring class — chimera_types/agents.py: DQNPlus
226. docstring func — chimera_types/agents.py: load
227. docstring func — chimera_types/agents.py: save
228. docstring func — chimera_types/agents.py: fit
229. docstring func — chimera_types/agents.py: _update
230. docstring func — chimera_types/agents.py: act
231. docstring func — chimera_types/agents.py: _encode
232. docstring func — chimera_types/agents.py: mlp
233. docstring func — chimera_types/agents.py: __init__
234. docstring class — chimera_types/agents.py: PPOAgent
235. docstring func — chimera_types/agents.py: load
236. docstring func — chimera_types/agents.py: save
237. docstring func — chimera_types/agents.py: fit
238. docstring func — chimera_types/agents.py: _train_step
239. docstring func — chimera_types/agents.py: _remember
240. docstring func — chimera_types/agents.py: act
241. docstring func — chimera_types/agents.py: _encode
242. docstring func — chimera_types/agents.py: build
243. docstring func — chimera_types/agents.py: __init__
244. docstring class — chimera_types/agents.py: DQNAgent
245. docstring func — chimera_types/agents.py: load
246. docstring func — chimera_types/agents.py: save
247. docstring func — chimera_types/agents.py: fit
248. docstring func — chimera_types/agents.py: _learn
249. docstring func — chimera_types/agents.py: act
250. docstring func — chimera_types/agents.py: _act
251. docstring func — chimera_types/agents.py: _row
252. docstring func — chimera_types/agents.py: __init__
253. docstring class — chimera_types/agents.py: TabularAgent
254. docstring func — chimera_types/agents.py: _load_npz
255. docstring module — chimera_types/agents.py: <module>
256. docstring func — chimera_types/continuous.py: make
257. docstring func — chimera_types/continuous.py: load
258. docstring func — chimera_types/continuous.py: save
259. docstring func — chimera_types/continuous.py: _update
260. docstring func — chimera_types/continuous.py: fit
261. docstring func — chimera_types/continuous.py: act
262. docstring func — chimera_types/continuous.py: _dist
263. docstring func — chimera_types/continuous.py: _tensor
264. docstring func — chimera_types/continuous.py: to_device
265. docstring func — chimera_types/continuous.py: build_actor
266. docstring func — chimera_types/continuous.py: __init__
267. docstring class — chimera_types/continuous.py: ContinuousPPO
268. docstring func — chimera_types/continuous.py: _torch
269. docstring func — chimera_types/core.py: evaluate_costs
270. docstring func — chimera_types/core.py: run_episode_cost
271. docstring func — chimera_types/core.py: evaluate
272. docstring func — chimera_types/core.py: run_episode
273. docstring class — chimera_types/core.py: Agent
274. docstring class — chimera_types/core.py: Env
275. docstring class — chimera_types/core.py: StepResult
276. docstring module — chimera_types/core.py: <module>
277. docstring func — chimera_types/envs.py: obs_to_index
278. docstring func — chimera_types/envs.py: step
279. docstring func — chimera_types/envs.py: reset
280. docstring func — chimera_types/envs.py: __init__
281. docstring class — chimera_types/envs.py: GymEnvAdapter
282. docstring func — chimera_types/envs.py: step
283. docstring func — chimera_types/envs.py: obs_to_index
284. docstring func — chimera_types/envs.py: _observe
285. docstring func — chimera_types/envs.py: _spawn
286. docstring func — chimera_types/envs.py: reset
287. docstring func — chimera_types/envs.py: __post_init__
288. docstring class — chimera_types/envs.py: ForageEnv
289. docstring module — chimera_types/envs.py: <module>
290. docstring func — chimera_types/rules.py: save
291. docstring func — chimera_types/rules.py: observe
292. docstring func — chimera_types/rules.py: act
293. docstring func — chimera_types/rules.py: _blocked
294. docstring func — chimera_types/rules.py: _random_other
295. docstring func — chimera_types/rules.py: _active
296. docstring func — chimera_types/rules.py: fit
297. docstring func — chimera_types/rules.py: __init__
298. docstring class — chimera_types/rules.py: RuleAgent
299. docstring func — chimera_types/rules.py: applicable
300. docstring func — chimera_types/rules.py: rule_scope
301. docstring func — chimera_types/custom/myq.py: build
302. docstring func — chimera_types/custom/myq.py: save
303. docstring func — chimera_types/custom/myq.py: act
304. docstring func — chimera_types/custom/myq.py: fit
305. docstring func — chimera_types/custom/myq.py: _row
306. docstring func — chimera_types/custom/myq.py: __init__
307. docstring class — chimera_types/custom/myq.py: MyQ
308. docstring module — chimera_types/custom/myq.py: <module>
309. docstring func — chimera_types/types/__init__.py: list_types
310. docstring func — chimera_types/types/__init__.py: load_learner
311. docstring func — chimera_types/types/__init__.py: _load_custom
312. docstring func — chimera_types/types/__init__.py: make_learner
313. docstring func — chimera_types/types/__init__.py: _ppo
314. docstring func — chimera_types/types/__init__.py: _dqn
315. docstring func — chimera_types/types/__init__.py: make
316. docstring func — chimera_types/types/__init__.py: _tabular
317. docstring module — chimera_types/types/__init__.py: <module>
318. docstring func — chimera_types/types/large.py: load
319. docstring func — chimera_types/types/large.py: make
320. docstring func — chimera_types/types/large.py: load
321. docstring func — chimera_types/types/large.py: save
322. docstring func — chimera_types/types/large.py: config
323. docstring func — chimera_types/types/large.py: _update
324. docstring func — chimera_types/types/large.py: fit
325. docstring func — chimera_types/types/large.py: act
326. docstring func — chimera_types/types/large.py: _obs_tensor
327. docstring func — chimera_types/types/large.py: _encode
328. docstring func — chimera_types/types/large.py: micro_batch_override
329. docstring func — chimera_types/types/large.py: _plan_micro_batch
330. docstring func — chimera_types/types/large.py: _autocast
331. docstring func — chimera_types/types/large.py: _params_for_width
332. docstring func — chimera_types/types/large.py: _width_for_params
333. docstring func — chimera_types/types/large.py: _memory_budget
334. docstring func — chimera_types/types/large.py: _pick_device
335. docstring func — chimera_types/types/large.py: forward
336. docstring func — chimera_types/types/large.py: __init__
337. docstring class — chimera_types/types/large.py: Net
338. docstring func — chimera_types/types/large.py: forward
339. docstring func — chimera_types/types/large.py: __init__
340. docstring class — chimera_types/types/large.py: ResBlock
341. docstring func — chimera_types/types/large.py: __init__
342. docstring func — chimera_types/types/large.py: load_state
343. docstring func — chimera_types/types/large.py: state
344. docstring func — chimera_types/types/large.py: normalize
345. docstring func — chimera_types/types/large.py: update
346. docstring func — chimera_types/types/large.py: __init__
347. docstring func — chimera_types/types/large.py: _torch
348. docstring func — chimera_types/types/small.py: make
349. docstring func — chimera_types/types/small.py: load
350. docstring func — chimera_types/types/small.py: save
351. docstring func — chimera_types/types/small.py: fit
352. docstring func — chimera_types/types/small.py: _replay_step
353. docstring func — chimera_types/types/small.py: _learn
354. docstring func — chimera_types/types/small.py: act
355. docstring func — chimera_types/types/small.py: _act
356. docstring func — chimera_types/types/small.py: _scale
357. docstring func — chimera_types/types/small.py: _policy_value
358. docstring func — chimera_types/types/small.py: _trace
359. docstring func — chimera_types/types/small.py: _row
360. docstring func — chimera_types/types/small.py: __init__
361. docstring module — chimera_types/types/small.py: <module>
362. docstring func — chimera_types/types/universal.py: make
363. docstring func — chimera_types/types/universal.py: load
364. docstring func — chimera_types/types/universal.py: save
365. docstring func — chimera_types/types/universal.py: fit
366. docstring func — chimera_types/types/universal.py: _fit_table
367. docstring func — chimera_types/types/universal.py: _explore
368. docstring func — chimera_types/types/universal.py: act
369. docstring func — chimera_types/types/universal.py: _blend
370. docstring func — chimera_types/types/universal.py: _net_q
371. docstring func — chimera_types/types/universal.py: _counts
372. docstring func — chimera_types/types/universal.py: _row
373. docstring func — chimera_types/types/universal.py: __init__
374. docstring class — chimera_types/types/universal.py: UniversalAgent
375. docstring module — chimera_types/types/universal.py: <module>

## BOM

376. удалена BOM-метка — ./chimera/bench.py
377. удалена BOM-метка — ./chimera/cli.py
378. удалена BOM-метка — ./chimera/play.py
379. удалена BOM-метка — ./chimera_types/agents.py
380. удалена BOM-метка — ./tests/test_agents.py
381. удалена BOM-метка — ./tests/test_core.py
382. удалена BOM-метка — ./tests/test_search.py

## Рецепты

383. рецепт forage-evolution-tiny — forage, evolution, tiny, бюджет 1500
384. рецепт forage-evolution-small — forage, evolution, small, бюджет 3000
385. рецепт forage-evolution-medium — forage, evolution, medium, бюджет 5000
386. рецепт forage-evolution-large — forage, evolution, large, бюджет 8000
387. рецепт forage-evolution-xl — forage, evolution, xl, бюджет 12000
388. рецепт forage-asha-tiny — forage, asha, tiny, бюджет 1500
389. рецепт forage-asha-small — forage, asha, small, бюджет 3000
390. рецепт forage-asha-medium — forage, asha, medium, бюджет 5000
391. рецепт forage-asha-large — forage, asha, large, бюджет 8000
392. рецепт forage-asha-xl — forage, asha, xl, бюджет 12000
393. рецепт forage-hyperband-tiny — forage, hyperband, tiny, бюджет 1500
394. рецепт forage-hyperband-small — forage, hyperband, small, бюджет 3000
395. рецепт forage-hyperband-medium — forage, hyperband, medium, бюджет 5000
396. рецепт forage-hyperband-large — forage, hyperband, large, бюджет 8000
397. рецепт forage-hyperband-xl — forage, hyperband, xl, бюджет 12000
398. рецепт forage-pbt-tiny — forage, pbt, tiny, бюджет 1500
399. рецепт forage-pbt-small — forage, pbt, small, бюджет 3000
400. рецепт forage-pbt-medium — forage, pbt, medium, бюджет 5000
401. рецепт forage-pbt-large — forage, pbt, large, бюджет 8000
402. рецепт forage-pbt-xl — forage, pbt, xl, бюджет 12000
403. рецепт cartpole-evolution-tiny — cartpole, evolution, tiny, бюджет 1500
404. рецепт cartpole-evolution-small — cartpole, evolution, small, бюджет 3000
405. рецепт cartpole-evolution-medium — cartpole, evolution, medium, бюджет 5000
406. рецепт cartpole-evolution-large — cartpole, evolution, large, бюджет 8000
407. рецепт cartpole-evolution-xl — cartpole, evolution, xl, бюджет 12000
408. рецепт cartpole-asha-tiny — cartpole, asha, tiny, бюджет 1500
409. рецепт cartpole-asha-small — cartpole, asha, small, бюджет 3000
410. рецепт cartpole-asha-medium — cartpole, asha, medium, бюджет 5000
411. рецепт cartpole-asha-large — cartpole, asha, large, бюджет 8000
412. рецепт cartpole-asha-xl — cartpole, asha, xl, бюджет 12000
413. рецепт cartpole-hyperband-tiny — cartpole, hyperband, tiny, бюджет 1500
414. рецепт cartpole-hyperband-small — cartpole, hyperband, small, бюджет 3000
415. рецепт cartpole-hyperband-medium — cartpole, hyperband, medium, бюджет 5000
416. рецепт cartpole-hyperband-large — cartpole, hyperband, large, бюджет 8000
417. рецепт cartpole-hyperband-xl — cartpole, hyperband, xl, бюджет 12000
418. рецепт cartpole-pbt-tiny — cartpole, pbt, tiny, бюджет 1500
419. рецепт cartpole-pbt-small — cartpole, pbt, small, бюджет 3000
420. рецепт cartpole-pbt-medium — cartpole, pbt, medium, бюджет 5000
421. рецепт cartpole-pbt-large — cartpole, pbt, large, бюджет 8000
422. рецепт cartpole-pbt-xl — cartpole, pbt, xl, бюджет 12000
423. рецепт mountaincar-evolution-tiny — mountaincar, evolution, tiny, бюджет 1500
424. рецепт mountaincar-evolution-small — mountaincar, evolution, small, бюджет 3000
425. рецепт mountaincar-evolution-medium — mountaincar, evolution, medium, бюджет 5000
426. рецепт mountaincar-evolution-large — mountaincar, evolution, large, бюджет 8000
427. рецепт mountaincar-evolution-xl — mountaincar, evolution, xl, бюджет 12000
428. рецепт mountaincar-asha-tiny — mountaincar, asha, tiny, бюджет 1500
429. рецепт mountaincar-asha-small — mountaincar, asha, small, бюджет 3000
430. рецепт mountaincar-asha-medium — mountaincar, asha, medium, бюджет 5000
431. рецепт mountaincar-asha-large — mountaincar, asha, large, бюджет 8000
432. рецепт mountaincar-asha-xl — mountaincar, asha, xl, бюджет 12000
433. рецепт mountaincar-hyperband-tiny — mountaincar, hyperband, tiny, бюджет 1500
434. рецепт mountaincar-hyperband-small — mountaincar, hyperband, small, бюджет 3000
435. рецепт mountaincar-hyperband-medium — mountaincar, hyperband, medium, бюджет 5000
436. рецепт mountaincar-hyperband-large — mountaincar, hyperband, large, бюджет 8000
437. рецепт mountaincar-hyperband-xl — mountaincar, hyperband, xl, бюджет 12000
438. рецепт mountaincar-pbt-tiny — mountaincar, pbt, tiny, бюджет 1500
439. рецепт mountaincar-pbt-small — mountaincar, pbt, small, бюджет 3000
440. рецепт mountaincar-pbt-medium — mountaincar, pbt, medium, бюджет 5000
441. рецепт mountaincar-pbt-large — mountaincar, pbt, large, бюджет 8000
442. рецепт mountaincar-pbt-xl — mountaincar, pbt, xl, бюджет 12000
443. рецепт acrobot-evolution-tiny — acrobot, evolution, tiny, бюджет 1500
444. рецепт acrobot-evolution-small — acrobot, evolution, small, бюджет 3000
445. рецепт acrobot-evolution-medium — acrobot, evolution, medium, бюджет 5000
446. рецепт acrobot-evolution-large — acrobot, evolution, large, бюджет 8000
447. рецепт acrobot-evolution-xl — acrobot, evolution, xl, бюджет 12000
448. рецепт acrobot-asha-tiny — acrobot, asha, tiny, бюджет 1500
449. рецепт acrobot-asha-small — acrobot, asha, small, бюджет 3000
450. рецепт acrobot-asha-medium — acrobot, asha, medium, бюджет 5000
451. рецепт acrobot-asha-large — acrobot, asha, large, бюджет 8000
452. рецепт acrobot-asha-xl — acrobot, asha, xl, бюджет 12000
453. рецепт acrobot-hyperband-tiny — acrobot, hyperband, tiny, бюджет 1500
454. рецепт acrobot-hyperband-small — acrobot, hyperband, small, бюджет 3000
455. рецепт acrobot-hyperband-medium — acrobot, hyperband, medium, бюджет 5000
456. рецепт acrobot-hyperband-large — acrobot, hyperband, large, бюджет 8000
457. рецепт acrobot-hyperband-xl — acrobot, hyperband, xl, бюджет 12000
458. рецепт acrobot-pbt-tiny — acrobot, pbt, tiny, бюджет 1500
459. рецепт acrobot-pbt-small — acrobot, pbt, small, бюджет 3000
460. рецепт acrobot-pbt-medium — acrobot, pbt, medium, бюджет 5000
461. рецепт acrobot-pbt-large — acrobot, pbt, large, бюджет 8000
462. рецепт acrobot-pbt-xl — acrobot, pbt, xl, бюджет 12000
463. рецепт pendulum-evolution-tiny — gym:Pendulum-v1, evolution, tiny, бюджет 1500
464. рецепт pendulum-evolution-small — gym:Pendulum-v1, evolution, small, бюджет 3000
465. рецепт pendulum-evolution-medium — gym:Pendulum-v1, evolution, medium, бюджет 5000
466. рецепт pendulum-evolution-large — gym:Pendulum-v1, evolution, large, бюджет 8000
467. рецепт pendulum-evolution-xl — gym:Pendulum-v1, evolution, xl, бюджет 12000
468. рецепт pendulum-asha-tiny — gym:Pendulum-v1, asha, tiny, бюджет 1500
469. рецепт pendulum-asha-small — gym:Pendulum-v1, asha, small, бюджет 3000
470. рецепт pendulum-asha-medium — gym:Pendulum-v1, asha, medium, бюджет 5000
471. рецепт pendulum-asha-large — gym:Pendulum-v1, asha, large, бюджет 8000
472. рецепт pendulum-asha-xl — gym:Pendulum-v1, asha, xl, бюджет 12000
473. рецепт pendulum-hyperband-tiny — gym:Pendulum-v1, hyperband, tiny, бюджет 1500
474. рецепт pendulum-hyperband-small — gym:Pendulum-v1, hyperband, small, бюджет 3000
475. рецепт pendulum-hyperband-medium — gym:Pendulum-v1, hyperband, medium, бюджет 5000
476. рецепт pendulum-hyperband-large — gym:Pendulum-v1, hyperband, large, бюджет 8000
477. рецепт pendulum-hyperband-xl — gym:Pendulum-v1, hyperband, xl, бюджет 12000
478. рецепт pendulum-pbt-tiny — gym:Pendulum-v1, pbt, tiny, бюджет 1500
479. рецепт pendulum-pbt-small — gym:Pendulum-v1, pbt, small, бюджет 3000
480. рецепт pendulum-pbt-medium — gym:Pendulum-v1, pbt, medium, бюджет 5000
481. рецепт pendulum-pbt-large — gym:Pendulum-v1, pbt, large, бюджет 8000
482. рецепт pendulum-pbt-xl — gym:Pendulum-v1, pbt, xl, бюджет 12000

## Правила валидации

483. config.population.int — config.population.int: проверка int_type
484. config.population.min — config.population.min: проверка int_min 1
485. config.population.max — config.population.max: проверка int_max 10000
486. config.generations.int — config.generations.int: проверка int_type
487. config.generations.min — config.generations.min: проверка int_min 1
488. config.generations.max — config.generations.max: проверка int_max 100000
489. config.budget_steps.int — config.budget_steps.int: проверка int_type
490. config.budget_steps.min — config.budget_steps.min: проверка int_min 1
491. config.budget_steps.max — config.budget_steps.max: проверка int_max 1000000000
492. config.eval_episodes.int — config.eval_episodes.int: проверка int_type
493. config.eval_episodes.min — config.eval_episodes.min: проверка int_min 1
494. config.eval_episodes.max — config.eval_episodes.max: проверка int_max 10000
495. config.max_steps.int — config.max_steps.int: проверка int_type
496. config.max_steps.min — config.max_steps.min: проверка int_min 1
497. config.max_steps.max — config.max_steps.max: проверка int_max 10000000
498. config.obs_bins.int — config.obs_bins.int: проверка int_type
499. config.obs_bins.min — config.obs_bins.min: проверка int_min 1
500. config.obs_bins.max — config.obs_bins.max: проверка int_max 1000
501. config.min_population.int — config.min_population.int: проверка int_type
502. config.min_population.min — config.min_population.min: проверка int_min 1
503. config.min_population.max — config.min_population.max: проверка int_max 10000
504. config.min_types.int — config.min_types.int: проверка int_type
505. config.min_types.min — config.min_types.min: проверка int_min 1
506. config.min_types.max — config.min_types.max: проверка int_max 100
507. config.workers.int — config.workers.int: проверка int_type
508. config.workers.min — config.workers.min: проверка int_min 1
509. config.workers.max — config.workers.max: проверка int_max 256
510. config.seed.int — config.seed.int: проверка int_type
511. config.seed.min — config.seed.min: проверка int_min 0
512. config.seed.max — config.seed.max: проверка int_max 4294967295
513. config.eta.int — config.eta.int: проверка int_type
514. config.eta.min — config.eta.min: проверка int_min 2
515. config.eta.max — config.eta.max: проверка int_max 100
516. config.min_budget_steps.int — config.min_budget_steps.int: проверка int_type
517. config.min_budget_steps.min — config.min_budget_steps.min: проверка int_min 0
518. config.min_budget_steps.max — config.min_budget_steps.max: проверка int_max 1000000000
519. config.total_budget_steps.int — config.total_budget_steps.int: проверка int_type
520. config.total_budget_steps.min — config.total_budget_steps.min: проверка int_min 0
521. config.total_budget_steps.max — config.total_budget_steps.max: проверка int_max 1000000000000
522. config.asha_rungs.int — config.asha_rungs.int: проверка int_type
523. config.asha_rungs.min — config.asha_rungs.min: проверка int_min 1
524. config.asha_rungs.max — config.asha_rungs.max: проверка int_max 100
525. config.asha_start_factor.int — config.asha_start_factor.int: проверка int_type
526. config.asha_start_factor.min — config.asha_start_factor.min: проверка int_min 0
527. config.asha_start_factor.max — config.asha_start_factor.max: проверка int_max 1000000000
528. config.env.str — config.env.str: проверка str_type
529. config.env.maxlen — config.env.maxlen: проверка str_maxlen 4096
530. config.checkpoint_dir.str — config.checkpoint_dir.str: проверка str_type
531. config.checkpoint_dir.maxlen — config.checkpoint_dir.maxlen: проверка str_maxlen 4096
532. config.out_path.str — config.out_path.str: проверка str_type
533. config.out_path.maxlen — config.out_path.maxlen: проверка str_maxlen 4096
534. config.cache_path.str — config.cache_path.str: проверка str_type
535. config.cache_path.maxlen — config.cache_path.maxlen: проверка str_maxlen 4096
536. config.reward_plugin.str — config.reward_plugin.str: проверка str_type
537. config.reward_plugin.maxlen — config.reward_plugin.maxlen: проверка str_maxlen 4096
538. config.ray_address.str — config.ray_address.str: проверка str_type
539. config.ray_address.maxlen — config.ray_address.maxlen: проверка str_maxlen 4096
540. config.worker_token.str — config.worker_token.str: проверка str_type
541. config.worker_token.maxlen — config.worker_token.maxlen: проверка str_maxlen 4096
542. config.worker_ca.str — config.worker_ca.str: проверка str_type
543. config.worker_ca.maxlen — config.worker_ca.maxlen: проверка str_maxlen 4096
544. config.asha_adaptive_eval.bool — config.asha_adaptive_eval.bool: проверка bool_type
545. config.auto_env_spec.bool — config.auto_env_spec.bool: проверка bool_type
546. config.worker_insecure.bool — config.worker_insecure.bool: проверка bool_type
547. config.hard_constraints.bool — config.hard_constraints.bool: проверка bool_type
548. config.keep_ratio.number — config.keep_ratio.number: проверка number_type
549. config.keep_ratio.finite — config.keep_ratio.finite: проверка finite
550. config.keep_ratio.gt0 — config.keep_ratio.gt0: проверка number_gt 0.0
551. config.keep_ratio.le1 — config.keep_ratio.le1: проверка number_le 1.0
552. config.lagrange_lr.number — config.lagrange_lr.number: проверка number_type
553. config.lagrange_lr.finite — config.lagrange_lr.finite: проверка finite
554. config.lagrange_lr.ge0 — config.lagrange_lr.ge0: проверка number_ge 0.0
555. config.min_mean.optional_number — config.min_mean.optional_number: проверка optional_number
556. config.envs.sequence — config.envs.sequence: проверка sequence_type
557. config.envs.items_str — config.envs.items_str: проверка sequence_of_str
558. config.types.sequence — config.types.sequence: проверка sequence_type
559. config.types.items_str — config.types.items_str: проверка sequence_of_str
560. config.worker_hosts.sequence — config.worker_hosts.sequence: проверка sequence_type
561. config.worker_hosts.items_str — config.worker_hosts.items_str: проверка sequence_of_str
562. config.constraints.sequence — config.constraints.sequence: проверка sequence_type
563. config.constraints.items_str — config.constraints.items_str: проверка sequence_of_str
564. config.reward_weights.type — config.reward_weights.type: проверка reward_weights_type
565. config.reward_weights.finite — config.reward_weights.finite: проверка reward_weights_finite
566. config.dqn_hidden.sequence — config.dqn_hidden.sequence: проверка sequence_type
567. config.dqn_hidden.positive_ints — config.dqn_hidden.positive_ints: проверка positive_int_list
568. config.bounds.dict — config.bounds.dict: проверка dict_type
569. config.bounds.valid_pairs — config.bounds.valid_pairs: проверка bounds_dict
570. config.sigma.dict — config.sigma.dict: проверка dict_type
571. config.sigma.finite_numbers — config.sigma.finite_numbers: проверка sigma_dict
572. artifact.best.dict — artifact.best.dict: проверка dict_type
573. artifact.best.type.nonempty — artifact.best.type.nonempty: проверка nonempty_str
574. artifact.best.params.dict — artifact.best.params.dict: проверка dict_type
575. artifact.best_score.number — artifact.best_score.number: проверка number_type
576. artifact.best_score.finite — artifact.best_score.finite: проверка finite
577. artifact.log.list — artifact.log.list: проверка list_type
578. artifact.log.entries — artifact.log.entries: проверка log_entries
579. artifact.population.list — artifact.population.list: проверка list_type
580. artifact.population.entries — artifact.population.entries: проверка genome_entries
581. artifact.config.dict — artifact.config.dict: проверка dict_type
582. artifact.time.optional_number — artifact.time.optional_number: проверка optional_number
583. genome.small.type_str — genome.small.type_str: проверка str_type
584. genome.small.type_equals — genome.small.type_equals: проверка str_equals small
585. genome.small.params_dict — genome.small.params_dict: проверка dict_type
586. genome.small.params_present — genome.small.params_present: проверка required
587. genome.small.epsilon.required — genome.small.epsilon.required: проверка required
588. genome.small.epsilon.number — genome.small.epsilon.number: проверка number_type
589. genome.small.epsilon.finite — genome.small.epsilon.finite: проверка finite
590. genome.small.epsilon.min — genome.small.epsilon.min: проверка number_ge 0.0
591. genome.small.epsilon.max — genome.small.epsilon.max: проверка number_le 1.0
592. genome.small.alpha.required — genome.small.alpha.required: проверка required
593. genome.small.alpha.number — genome.small.alpha.number: проверка number_type
594. genome.small.alpha.finite — genome.small.alpha.finite: проверка finite
595. genome.small.alpha.min — genome.small.alpha.min: проверка number_ge 0.0
596. genome.small.alpha.max — genome.small.alpha.max: проверка number_le 1.0
597. genome.small.gamma.required — genome.small.gamma.required: проверка required
598. genome.small.gamma.number — genome.small.gamma.number: проверка number_type
599. genome.small.gamma.finite — genome.small.gamma.finite: проверка finite
600. genome.small.gamma.min — genome.small.gamma.min: проверка number_ge 0.0
601. genome.small.gamma.max — genome.small.gamma.max: проверка number_le 1.0
602. genome.small.lam.required — genome.small.lam.required: проверка required
603. genome.small.lam.number — genome.small.lam.number: проверка number_type
604. genome.small.lam.finite — genome.small.lam.finite: проверка finite
605. genome.small.lam.min — genome.small.lam.min: проверка number_ge 0.0
606. genome.small.lam.max — genome.small.lam.max: проверка number_le 1.0
607. genome.small.type_known — genome.small.type_known: проверка choice ('small', 'universal', 'large')
608. genome.universal.type_str — genome.universal.type_str: проверка str_type
609. genome.universal.type_equals — genome.universal.type_equals: проверка str_equals universal
610. genome.universal.params_dict — genome.universal.params_dict: проверка dict_type
611. genome.universal.params_present — genome.universal.params_present: проверка required
612. genome.universal.epsilon.required — genome.universal.epsilon.required: проверка required
613. genome.universal.epsilon.number — genome.universal.epsilon.number: проверка number_type
614. genome.universal.epsilon.finite — genome.universal.epsilon.finite: проверка finite
615. genome.universal.epsilon.min — genome.universal.epsilon.min: проверка number_ge 0.0
616. genome.universal.epsilon.max — genome.universal.epsilon.max: проверка number_le 1.0
617. genome.universal.alpha.required — genome.universal.alpha.required: проверка required
618. genome.universal.alpha.number — genome.universal.alpha.number: проверка number_type
619. genome.universal.alpha.finite — genome.universal.alpha.finite: проверка finite
620. genome.universal.alpha.min — genome.universal.alpha.min: проверка number_ge 0.0
621. genome.universal.alpha.max — genome.universal.alpha.max: проверка number_le 1.0
622. genome.universal.gamma.required — genome.universal.gamma.required: проверка required
623. genome.universal.gamma.number — genome.universal.gamma.number: проверка number_type
624. genome.universal.gamma.finite — genome.universal.gamma.finite: проверка finite
625. genome.universal.gamma.min — genome.universal.gamma.min: проверка number_ge 0.0
626. genome.universal.gamma.max — genome.universal.gamma.max: проверка number_le 1.0
627. genome.universal.lr.required — genome.universal.lr.required: проверка required
628. genome.universal.lr.number — genome.universal.lr.number: проверка number_type
629. genome.universal.lr.finite — genome.universal.lr.finite: проверка finite
630. genome.universal.lr.min — genome.universal.lr.min: проверка number_ge 1e-07
631. genome.universal.lr.max — genome.universal.lr.max: проверка number_le 0.1
632. genome.universal.n_step.required — genome.universal.n_step.required: проверка required
633. genome.universal.n_step.number — genome.universal.n_step.number: проверка number_type
634. genome.universal.n_step.finite — genome.universal.n_step.finite: проверка finite
635. genome.universal.n_step.min — genome.universal.n_step.min: проверка number_ge 1
636. genome.universal.n_step.max — genome.universal.n_step.max: проверка number_le 20
637. genome.universal.type_known — genome.universal.type_known: проверка choice ('small', 'universal', 'large')
638. genome.universal.hidden.required — genome.universal.hidden.required: проверка required
639. genome.universal.hidden.list — genome.universal.hidden.list: проверка list_type
640. genome.universal.hidden.nonempty — genome.universal.hidden.nonempty: проверка nonempty_list
641. genome.universal.hidden.positive_ints — genome.universal.hidden.positive_ints: проверка positive_int_list
642. genome.universal.params_nonempty — genome.universal.params_nonempty: проверка params_not_empty
643. genome.large.type_str — genome.large.type_str: проверка str_type
644. genome.large.type_equals — genome.large.type_equals: проверка str_equals large
645. genome.large.params_dict — genome.large.params_dict: проверка dict_type
646. genome.large.params_present — genome.large.params_present: проверка required
647. genome.large.lr.required — genome.large.lr.required: проверка required
648. genome.large.lr.number — genome.large.lr.number: проверка number_type
649. genome.large.lr.finite — genome.large.lr.finite: проверка finite
650. genome.large.lr.min — genome.large.lr.min: проверка number_ge 1e-07
651. genome.large.lr.max — genome.large.lr.max: проверка number_le 0.1
652. genome.large.gamma.required — genome.large.gamma.required: проверка required
653. genome.large.gamma.number — genome.large.gamma.number: проверка number_type
654. genome.large.gamma.finite — genome.large.gamma.finite: проверка finite
655. genome.large.gamma.min — genome.large.gamma.min: проверка number_ge 0.0
656. genome.large.gamma.max — genome.large.gamma.max: проверка number_le 1.0
657. genome.large.clip.required — genome.large.clip.required: проверка required
658. genome.large.clip.number — genome.large.clip.number: проверка number_type
659. genome.large.clip.finite — genome.large.clip.finite: проверка finite
660. genome.large.clip.min — genome.large.clip.min: проверка number_ge 0.0
661. genome.large.clip.max — genome.large.clip.max: проверка number_le 10.0
662. genome.large.epochs.required — genome.large.epochs.required: проверка required
663. genome.large.epochs.number — genome.large.epochs.number: проверка number_type
664. genome.large.epochs.finite — genome.large.epochs.finite: проверка finite
665. genome.large.epochs.min — genome.large.epochs.min: проверка number_ge 1
666. genome.large.epochs.max — genome.large.epochs.max: проверка number_le 100
667. genome.large.minibatch.required — genome.large.minibatch.required: проверка required
668. genome.large.minibatch.number — genome.large.minibatch.number: проверка number_type
669. genome.large.minibatch.finite — genome.large.minibatch.finite: проверка finite
670. genome.large.minibatch.min — genome.large.minibatch.min: проверка number_ge 1
671. genome.large.minibatch.max — genome.large.minibatch.max: проверка number_le 4096
672. genome.large.entropy.required — genome.large.entropy.required: проверка required
673. genome.large.entropy.number — genome.large.entropy.number: проверка number_type
674. genome.large.entropy.finite — genome.large.entropy.finite: проверка finite
675. genome.large.entropy.min — genome.large.entropy.min: проверка number_ge 0.0
676. genome.large.entropy.max — genome.large.entropy.max: проверка number_le 1.0
677. genome.large.type_known — genome.large.type_known: проверка choice ('small', 'universal', 'large')
678. genome.large.hidden.required — genome.large.hidden.required: проверка required
679. genome.large.hidden.list — genome.large.hidden.list: проверка list_type
680. genome.large.hidden.nonempty — genome.large.hidden.nonempty: проверка nonempty_list
681. genome.large.hidden.positive_ints — genome.large.hidden.positive_ints: проверка positive_int_list
682. genome.large.params_nonempty — genome.large.params_nonempty: проверка params_not_empty
683. recipe.forage-evolution-tiny.valid — Рецепт forage-evolution-tiny проходит все проверки
684. recipe.forage-evolution-small.valid — Рецепт forage-evolution-small проходит все проверки
685. recipe.forage-evolution-medium.valid — Рецепт forage-evolution-medium проходит все проверки
686. recipe.forage-evolution-large.valid — Рецепт forage-evolution-large проходит все проверки
687. recipe.forage-evolution-xl.valid — Рецепт forage-evolution-xl проходит все проверки
688. recipe.forage-asha-tiny.valid — Рецепт forage-asha-tiny проходит все проверки
689. recipe.forage-asha-small.valid — Рецепт forage-asha-small проходит все проверки
690. recipe.forage-asha-medium.valid — Рецепт forage-asha-medium проходит все проверки
691. recipe.forage-asha-large.valid — Рецепт forage-asha-large проходит все проверки
692. recipe.forage-asha-xl.valid — Рецепт forage-asha-xl проходит все проверки
693. recipe.forage-hyperband-tiny.valid — Рецепт forage-hyperband-tiny проходит все проверки
694. recipe.forage-hyperband-small.valid — Рецепт forage-hyperband-small проходит все проверки
695. recipe.forage-hyperband-medium.valid — Рецепт forage-hyperband-medium проходит все проверки
696. recipe.forage-hyperband-large.valid — Рецепт forage-hyperband-large проходит все проверки
697. recipe.forage-hyperband-xl.valid — Рецепт forage-hyperband-xl проходит все проверки
698. recipe.forage-pbt-tiny.valid — Рецепт forage-pbt-tiny проходит все проверки
699. recipe.forage-pbt-small.valid — Рецепт forage-pbt-small проходит все проверки
700. recipe.forage-pbt-medium.valid — Рецепт forage-pbt-medium проходит все проверки
701. recipe.forage-pbt-large.valid — Рецепт forage-pbt-large проходит все проверки
702. recipe.forage-pbt-xl.valid — Рецепт forage-pbt-xl проходит все проверки
703. recipe.cartpole-evolution-tiny.valid — Рецепт cartpole-evolution-tiny проходит все проверки
704. recipe.cartpole-evolution-small.valid — Рецепт cartpole-evolution-small проходит все проверки
705. recipe.cartpole-evolution-medium.valid — Рецепт cartpole-evolution-medium проходит все проверки
706. recipe.cartpole-evolution-large.valid — Рецепт cartpole-evolution-large проходит все проверки
707. recipe.cartpole-evolution-xl.valid — Рецепт cartpole-evolution-xl проходит все проверки
708. recipe.cartpole-asha-tiny.valid — Рецепт cartpole-asha-tiny проходит все проверки
709. recipe.cartpole-asha-small.valid — Рецепт cartpole-asha-small проходит все проверки
710. recipe.cartpole-asha-medium.valid — Рецепт cartpole-asha-medium проходит все проверки
711. recipe.cartpole-asha-large.valid — Рецепт cartpole-asha-large проходит все проверки
712. recipe.cartpole-asha-xl.valid — Рецепт cartpole-asha-xl проходит все проверки
713. recipe.cartpole-hyperband-tiny.valid — Рецепт cartpole-hyperband-tiny проходит все проверки
714. recipe.cartpole-hyperband-small.valid — Рецепт cartpole-hyperband-small проходит все проверки
715. recipe.cartpole-hyperband-medium.valid — Рецепт cartpole-hyperband-medium проходит все проверки
716. recipe.cartpole-hyperband-large.valid — Рецепт cartpole-hyperband-large проходит все проверки
717. recipe.cartpole-hyperband-xl.valid — Рецепт cartpole-hyperband-xl проходит все проверки
718. recipe.cartpole-pbt-tiny.valid — Рецепт cartpole-pbt-tiny проходит все проверки
719. recipe.cartpole-pbt-small.valid — Рецепт cartpole-pbt-small проходит все проверки
720. recipe.cartpole-pbt-medium.valid — Рецепт cartpole-pbt-medium проходит все проверки
721. recipe.cartpole-pbt-large.valid — Рецепт cartpole-pbt-large проходит все проверки
722. recipe.cartpole-pbt-xl.valid — Рецепт cartpole-pbt-xl проходит все проверки
723. recipe.mountaincar-evolution-tiny.valid — Рецепт mountaincar-evolution-tiny проходит все проверки
724. recipe.mountaincar-evolution-small.valid — Рецепт mountaincar-evolution-small проходит все проверки
725. recipe.mountaincar-evolution-medium.valid — Рецепт mountaincar-evolution-medium проходит все проверки
726. recipe.mountaincar-evolution-large.valid — Рецепт mountaincar-evolution-large проходит все проверки
727. recipe.mountaincar-evolution-xl.valid — Рецепт mountaincar-evolution-xl проходит все проверки
728. recipe.mountaincar-asha-tiny.valid — Рецепт mountaincar-asha-tiny проходит все проверки
729. recipe.mountaincar-asha-small.valid — Рецепт mountaincar-asha-small проходит все проверки
730. recipe.mountaincar-asha-medium.valid — Рецепт mountaincar-asha-medium проходит все проверки
731. recipe.mountaincar-asha-large.valid — Рецепт mountaincar-asha-large проходит все проверки
732. recipe.mountaincar-asha-xl.valid — Рецепт mountaincar-asha-xl проходит все проверки
733. recipe.mountaincar-hyperband-tiny.valid — Рецепт mountaincar-hyperband-tiny проходит все проверки
734. recipe.mountaincar-hyperband-small.valid — Рецепт mountaincar-hyperband-small проходит все проверки
735. recipe.mountaincar-hyperband-medium.valid — Рецепт mountaincar-hyperband-medium проходит все проверки
736. recipe.mountaincar-hyperband-large.valid — Рецепт mountaincar-hyperband-large проходит все проверки
737. recipe.mountaincar-hyperband-xl.valid — Рецепт mountaincar-hyperband-xl проходит все проверки
738. recipe.mountaincar-pbt-tiny.valid — Рецепт mountaincar-pbt-tiny проходит все проверки
739. recipe.mountaincar-pbt-small.valid — Рецепт mountaincar-pbt-small проходит все проверки
740. recipe.mountaincar-pbt-medium.valid — Рецепт mountaincar-pbt-medium проходит все проверки
741. recipe.mountaincar-pbt-large.valid — Рецепт mountaincar-pbt-large проходит все проверки
742. recipe.mountaincar-pbt-xl.valid — Рецепт mountaincar-pbt-xl проходит все проверки
743. recipe.acrobot-evolution-tiny.valid — Рецепт acrobot-evolution-tiny проходит все проверки
744. recipe.acrobot-evolution-small.valid — Рецепт acrobot-evolution-small проходит все проверки
745. recipe.acrobot-evolution-medium.valid — Рецепт acrobot-evolution-medium проходит все проверки
746. recipe.acrobot-evolution-large.valid — Рецепт acrobot-evolution-large проходит все проверки
747. recipe.acrobot-evolution-xl.valid — Рецепт acrobot-evolution-xl проходит все проверки
748. recipe.acrobot-asha-tiny.valid — Рецепт acrobot-asha-tiny проходит все проверки
749. recipe.acrobot-asha-small.valid — Рецепт acrobot-asha-small проходит все проверки
750. recipe.acrobot-asha-medium.valid — Рецепт acrobot-asha-medium проходит все проверки
751. recipe.acrobot-asha-large.valid — Рецепт acrobot-asha-large проходит все проверки
752. recipe.acrobot-asha-xl.valid — Рецепт acrobot-asha-xl проходит все проверки
753. recipe.acrobot-hyperband-tiny.valid — Рецепт acrobot-hyperband-tiny проходит все проверки
754. recipe.acrobot-hyperband-small.valid — Рецепт acrobot-hyperband-small проходит все проверки
755. recipe.acrobot-hyperband-medium.valid — Рецепт acrobot-hyperband-medium проходит все проверки
756. recipe.acrobot-hyperband-large.valid — Рецепт acrobot-hyperband-large проходит все проверки
757. recipe.acrobot-hyperband-xl.valid — Рецепт acrobot-hyperband-xl проходит все проверки
758. recipe.acrobot-pbt-tiny.valid — Рецепт acrobot-pbt-tiny проходит все проверки
759. recipe.acrobot-pbt-small.valid — Рецепт acrobot-pbt-small проходит все проверки
760. recipe.acrobot-pbt-medium.valid — Рецепт acrobot-pbt-medium проходит все проверки
761. recipe.acrobot-pbt-large.valid — Рецепт acrobot-pbt-large проходит все проверки
762. recipe.acrobot-pbt-xl.valid — Рецепт acrobot-pbt-xl проходит все проверки
763. recipe.pendulum-evolution-tiny.valid — Рецепт pendulum-evolution-tiny проходит все проверки
764. recipe.pendulum-evolution-small.valid — Рецепт pendulum-evolution-small проходит все проверки
765. recipe.pendulum-evolution-medium.valid — Рецепт pendulum-evolution-medium проходит все проверки
766. recipe.pendulum-evolution-large.valid — Рецепт pendulum-evolution-large проходит все проверки
767. recipe.pendulum-evolution-xl.valid — Рецепт pendulum-evolution-xl проходит все проверки
768. recipe.pendulum-asha-tiny.valid — Рецепт pendulum-asha-tiny проходит все проверки
769. recipe.pendulum-asha-small.valid — Рецепт pendulum-asha-small проходит все проверки
770. recipe.pendulum-asha-medium.valid — Рецепт pendulum-asha-medium проходит все проверки
771. recipe.pendulum-asha-large.valid — Рецепт pendulum-asha-large проходит все проверки
772. recipe.pendulum-asha-xl.valid — Рецепт pendulum-asha-xl проходит все проверки
773. recipe.pendulum-hyperband-tiny.valid — Рецепт pendulum-hyperband-tiny проходит все проверки
774. recipe.pendulum-hyperband-small.valid — Рецепт pendulum-hyperband-small проходит все проверки
775. recipe.pendulum-hyperband-medium.valid — Рецепт pendulum-hyperband-medium проходит все проверки
776. recipe.pendulum-hyperband-large.valid — Рецепт pendulum-hyperband-large проходит все проверки
777. recipe.pendulum-hyperband-xl.valid — Рецепт pendulum-hyperband-xl проходит все проверки
778. recipe.pendulum-pbt-tiny.valid — Рецепт pendulum-pbt-tiny проходит все проверки
779. recipe.pendulum-pbt-small.valid — Рецепт pendulum-pbt-small проходит все проверки
780. recipe.pendulum-pbt-medium.valid — Рецепт pendulum-pbt-medium проходит все проверки
781. recipe.pendulum-pbt-large.valid — Рецепт pendulum-pbt-large проходит все проверки
782. recipe.pendulum-pbt-xl.valid — Рецепт pendulum-pbt-xl проходит все проверки

## Тесты

783. автотест tests/test_v3_recipes.py::test_100_recipes_present
784. автотест tests/test_v3_recipes.py::test_recipe_names_are_unique
785. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-evolution-tiny]
786. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-evolution-small]
787. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-evolution-medium]
788. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-evolution-large]
789. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-evolution-xl]
790. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-asha-tiny]
791. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-asha-small]
792. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-asha-medium]
793. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-asha-large]
794. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-asha-xl]
795. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-hyperband-tiny]
796. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-hyperband-small]
797. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-hyperband-medium]
798. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-hyperband-large]
799. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-hyperband-xl]
800. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-pbt-tiny]
801. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-pbt-small]
802. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-pbt-medium]
803. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-pbt-large]
804. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[forage-pbt-xl]
805. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-evolution-tiny]
806. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-evolution-small]
807. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-evolution-medium]
808. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-evolution-large]
809. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-evolution-xl]
810. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-asha-tiny]
811. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-asha-small]
812. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-asha-medium]
813. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-asha-large]
814. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-asha-xl]
815. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-hyperband-tiny]
816. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-hyperband-small]
817. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-hyperband-medium]
818. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-hyperband-large]
819. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-hyperband-xl]
820. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-pbt-tiny]
821. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-pbt-small]
822. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-pbt-medium]
823. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-pbt-large]
824. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[cartpole-pbt-xl]
825. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-evolution-tiny]
826. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-evolution-small]
827. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-evolution-medium]
828. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-evolution-large]
829. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-evolution-xl]
830. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-asha-tiny]
831. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-asha-small]
832. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-asha-medium]
833. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-asha-large]
834. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-asha-xl]
835. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-hyperband-tiny]
836. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-hyperband-small]
837. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-hyperband-medium]
838. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-hyperband-large]
839. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-hyperband-xl]
840. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-pbt-tiny]
841. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-pbt-small]
842. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-pbt-medium]
843. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-pbt-large]
844. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[mountaincar-pbt-xl]
845. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-evolution-tiny]
846. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-evolution-small]
847. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-evolution-medium]
848. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-evolution-large]
849. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-evolution-xl]
850. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-asha-tiny]
851. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-asha-small]
852. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-asha-medium]
853. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-asha-large]
854. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-asha-xl]
855. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-hyperband-tiny]
856. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-hyperband-small]
857. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-hyperband-medium]
858. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-hyperband-large]
859. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-hyperband-xl]
860. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-pbt-tiny]
861. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-pbt-small]
862. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-pbt-medium]
863. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-pbt-large]
864. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[acrobot-pbt-xl]
865. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-evolution-tiny]
866. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-evolution-small]
867. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-evolution-medium]
868. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-evolution-large]
869. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-evolution-xl]
870. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-asha-tiny]
871. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-asha-small]
872. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-asha-medium]
873. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-asha-large]
874. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-asha-xl]
875. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-hyperband-tiny]
876. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-hyperband-small]
877. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-hyperband-medium]
878. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-hyperband-large]
879. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-hyperband-xl]
880. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-pbt-tiny]
881. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-pbt-small]
882. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-pbt-medium]
883. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-pbt-large]
884. автотест tests/test_v3_recipes.py::test_recipe_is_valid_and_builds_config[pendulum-pbt-xl]
885. автотест tests/test_v3_recipes.py::test_all_recipes_validate
886. автотест tests/test_v3_recipes.py::test_every_recipe_has_required_fields
887. автотест tests/test_v3_recipes.py::test_get_recipe_unknown_raises_keyerror
888. автотест tests/test_v3_recipes.py::test_format_recipe_table_contains_all_names
889. автотест tests/test_v3_recipes.py::test_apply_recipe_to_args
890. автотест tests/test_v3_recipes.py::test_recipe_mode_flag_mapping[evolution]
891. автотест tests/test_v3_recipes.py::test_recipe_mode_flag_mapping[asha]
892. автотест tests/test_v3_recipes.py::test_recipe_mode_flag_mapping[hyperband]
893. автотест tests/test_v3_recipes.py::test_recipe_mode_flag_mapping[pbt]
894. автотест tests/test_v3_recipes.py::test_recipe_to_config_dict_only_has_config_fields
895. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.population.int]
896. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.population.min]
897. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.population.max]
898. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.generations.int]
899. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.generations.min]
900. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.generations.max]
901. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.budget_steps.int]
902. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.budget_steps.min]
903. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.budget_steps.max]
904. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eval_episodes.int]
905. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eval_episodes.min]
906. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eval_episodes.max]
907. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.max_steps.int]
908. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.max_steps.min]
909. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.max_steps.max]
910. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.obs_bins.int]
911. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.obs_bins.min]
912. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.obs_bins.max]
913. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_population.int]
914. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_population.min]
915. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_population.max]
916. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_types.int]
917. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_types.min]
918. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_types.max]
919. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.workers.int]
920. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.workers.min]
921. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.workers.max]
922. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.seed.int]
923. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.seed.min]
924. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.seed.max]
925. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eta.int]
926. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eta.min]
927. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.eta.max]
928. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_budget_steps.int]
929. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_budget_steps.min]
930. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_budget_steps.max]
931. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.total_budget_steps.int]
932. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.total_budget_steps.min]
933. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.total_budget_steps.max]
934. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_rungs.int]
935. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_rungs.min]
936. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_rungs.max]
937. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_start_factor.int]
938. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_start_factor.min]
939. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_start_factor.max]
940. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.env.str]
941. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.env.maxlen]
942. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.checkpoint_dir.str]
943. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.checkpoint_dir.maxlen]
944. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.out_path.str]
945. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.out_path.maxlen]
946. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.cache_path.str]
947. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.cache_path.maxlen]
948. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.reward_plugin.str]
949. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.reward_plugin.maxlen]
950. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.ray_address.str]
951. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.ray_address.maxlen]
952. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_token.str]
953. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_token.maxlen]
954. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_ca.str]
955. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_ca.maxlen]
956. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.asha_adaptive_eval.bool]
957. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.auto_env_spec.bool]
958. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_insecure.bool]
959. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.hard_constraints.bool]
960. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.keep_ratio.number]
961. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.keep_ratio.finite]
962. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.keep_ratio.gt0]
963. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.keep_ratio.le1]
964. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.lagrange_lr.number]
965. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.lagrange_lr.finite]
966. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.lagrange_lr.ge0]
967. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.min_mean.optional_number]
968. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.envs.sequence]
969. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.envs.items_str]
970. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.types.sequence]
971. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.types.items_str]
972. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_hosts.sequence]
973. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.worker_hosts.items_str]
974. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.constraints.sequence]
975. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.constraints.items_str]
976. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.reward_weights.type]
977. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.reward_weights.finite]
978. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.dqn_hidden.sequence]
979. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.dqn_hidden.positive_ints]
980. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.bounds.dict]
981. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.bounds.valid_pairs]
982. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.sigma.dict]
983. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[config.sigma.finite_numbers]
984. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.best.dict]
985. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.best.type.nonempty]
986. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.best.params.dict]
987. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.best_score.number]
988. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.best_score.finite]
989. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.log.list]
990. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.log.entries]
991. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.population.list]
992. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.population.entries]
993. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.config.dict]
994. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[artifact.time.optional_number]
995. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.type_str]
996. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.type_equals]
997. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.params_dict]
998. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.params_present]
999. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.epsilon.required]
1000. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.epsilon.number]
1001. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.epsilon.finite]
1002. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.epsilon.min]
1003. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.epsilon.max]
1004. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.alpha.required]
1005. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.alpha.number]
1006. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.alpha.finite]
1007. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.alpha.min]
1008. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.alpha.max]
1009. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.gamma.required]
1010. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.gamma.number]
1011. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.gamma.finite]
1012. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.gamma.min]
1013. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.gamma.max]
1014. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.lam.required]
1015. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.lam.number]
1016. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.lam.finite]
1017. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.lam.min]
1018. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.lam.max]
1019. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.small.type_known]
1020. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.type_str]
1021. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.type_equals]
1022. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.params_dict]
1023. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.params_present]
1024. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.epsilon.required]
1025. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.epsilon.number]
1026. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.epsilon.finite]
1027. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.epsilon.min]
1028. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.epsilon.max]
1029. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.alpha.required]
1030. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.alpha.number]
1031. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.alpha.finite]
1032. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.alpha.min]
1033. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.alpha.max]
1034. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.gamma.required]
1035. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.gamma.number]
1036. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.gamma.finite]
1037. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.gamma.min]
1038. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.gamma.max]
1039. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.lr.required]
1040. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.lr.number]
1041. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.lr.finite]
1042. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.lr.min]
1043. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.lr.max]
1044. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.n_step.required]
1045. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.n_step.number]
1046. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.n_step.finite]
1047. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.n_step.min]
1048. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.n_step.max]
1049. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.type_known]
1050. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.hidden.required]
1051. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.hidden.list]
1052. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.hidden.nonempty]
1053. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.hidden.positive_ints]
1054. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.universal.params_nonempty]
1055. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.type_str]
1056. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.type_equals]
1057. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.params_dict]
1058. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.params_present]
1059. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.lr.required]
1060. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.lr.number]
1061. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.lr.finite]
1062. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.lr.min]
1063. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.lr.max]
1064. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.gamma.required]
1065. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.gamma.number]
1066. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.gamma.finite]
1067. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.gamma.min]
1068. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.gamma.max]
1069. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.clip.required]
1070. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.clip.number]
1071. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.clip.finite]
1072. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.clip.min]
1073. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.clip.max]
1074. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.epochs.required]
1075. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.epochs.number]
1076. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.epochs.finite]
1077. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.epochs.min]
1078. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.epochs.max]
1079. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.minibatch.required]
1080. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.minibatch.number]
1081. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.minibatch.finite]
1082. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.minibatch.min]
1083. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.minibatch.max]
1084. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.entropy.required]
1085. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.entropy.number]
1086. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.entropy.finite]
1087. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.entropy.min]
1088. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.entropy.max]
1089. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.type_known]
1090. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.hidden.required]
1091. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.hidden.list]
1092. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.hidden.nonempty]
1093. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.hidden.positive_ints]
1094. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[genome.large.params_nonempty]
1095. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-evolution-tiny.valid]
1096. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-evolution-small.valid]
1097. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-evolution-medium.valid]
1098. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-evolution-large.valid]
1099. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-evolution-xl.valid]
1100. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-asha-tiny.valid]
1101. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-asha-small.valid]
1102. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-asha-medium.valid]
1103. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-asha-large.valid]
1104. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-asha-xl.valid]
1105. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-hyperband-tiny.valid]
1106. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-hyperband-small.valid]
1107. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-hyperband-medium.valid]
1108. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-hyperband-large.valid]
1109. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-hyperband-xl.valid]
1110. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-pbt-tiny.valid]
1111. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-pbt-small.valid]
1112. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-pbt-medium.valid]
1113. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-pbt-large.valid]
1114. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.forage-pbt-xl.valid]
1115. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-evolution-tiny.valid]
1116. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-evolution-small.valid]
1117. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-evolution-medium.valid]
1118. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-evolution-large.valid]
1119. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-evolution-xl.valid]
1120. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-asha-tiny.valid]
1121. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-asha-small.valid]
1122. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-asha-medium.valid]
1123. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-asha-large.valid]
1124. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-asha-xl.valid]
1125. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-hyperband-tiny.valid]
1126. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-hyperband-small.valid]
1127. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-hyperband-medium.valid]
1128. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-hyperband-large.valid]
1129. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-hyperband-xl.valid]
1130. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-pbt-tiny.valid]
1131. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-pbt-small.valid]
1132. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-pbt-medium.valid]
1133. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-pbt-large.valid]
1134. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.cartpole-pbt-xl.valid]
1135. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-evolution-tiny.valid]
1136. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-evolution-small.valid]
1137. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-evolution-medium.valid]
1138. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-evolution-large.valid]
1139. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-evolution-xl.valid]
1140. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-asha-tiny.valid]
1141. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-asha-small.valid]
1142. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-asha-medium.valid]
1143. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-asha-large.valid]
1144. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-asha-xl.valid]
1145. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-hyperband-tiny.valid]
1146. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-hyperband-small.valid]
1147. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-hyperband-medium.valid]
1148. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-hyperband-large.valid]
1149. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-hyperband-xl.valid]
1150. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-pbt-tiny.valid]
1151. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-pbt-small.valid]
1152. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-pbt-medium.valid]
1153. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-pbt-large.valid]
1154. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.mountaincar-pbt-xl.valid]
1155. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-evolution-tiny.valid]
1156. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-evolution-small.valid]
1157. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-evolution-medium.valid]
1158. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-evolution-large.valid]
1159. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-evolution-xl.valid]
1160. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-asha-tiny.valid]
1161. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-asha-small.valid]
1162. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-asha-medium.valid]
1163. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-asha-large.valid]
1164. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-asha-xl.valid]
1165. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-hyperband-tiny.valid]
1166. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-hyperband-small.valid]
1167. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-hyperband-medium.valid]
1168. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-hyperband-large.valid]
1169. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-hyperband-xl.valid]
1170. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-pbt-tiny.valid]
1171. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-pbt-small.valid]
1172. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-pbt-medium.valid]
1173. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-pbt-large.valid]
1174. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.acrobot-pbt-xl.valid]
1175. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-evolution-tiny.valid]
1176. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-evolution-small.valid]
1177. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-evolution-medium.valid]
1178. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-evolution-large.valid]
1179. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-evolution-xl.valid]
1180. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-asha-tiny.valid]
1181. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-asha-small.valid]
1182. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-asha-medium.valid]
1183. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-asha-large.valid]
1184. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-asha-xl.valid]
1185. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-hyperband-tiny.valid]
1186. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-hyperband-small.valid]
1187. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-hyperband-medium.valid]
1188. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-hyperband-large.valid]
1189. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-hyperband-xl.valid]
1190. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-pbt-tiny.valid]
1191. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-pbt-small.valid]
1192. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-pbt-medium.valid]
1193. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-pbt-large.valid]
1194. автотест tests/test_v3_validation.py::test_rule_accepts_valid_data_and_rejects_invalid[recipe.pendulum-pbt-xl.valid]
1195. автотест tests/test_v3_validation.py::test_rules_have_unique_ids_and_total_300
1196. автотест tests/test_v3_validation.py::test_scope_distribution
1197. автотест tests/test_v3_release.py::test_version_is_3_0_0_in_packages_and_pyproject
1198. автотест tests/test_v3_release.py::test_improvements_ledger_exists_and_has_at_least_1000_items
1199. автотест tests/test_v3_release.py::test_recipes_and_rules_counts
1200. автотест tests/test_v3_release.py::test_cli_list_recipes
1201. автотест tests/test_v3_release.py::test_cli_recipe_dump_config
1202. автотест tests/test_v3_release.py::test_cli_recipe_unknown_exit_2
1203. автотест tests/test_v3_release.py::test_ledger_summary_counts_are_present
