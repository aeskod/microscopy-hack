# Проверка физики симуляторов. Указатель

**С чего начать.** [Вердикт](ipt_validity_ru.md) даёт практический ответ.
[Состояние исследования](ipt_state_ru.md) передаёт работу новому ведущему.
[Реестр](ipt_register_ru.md) отделяет принятые выводы от гипотез и спорных
утверждений. Критерии до и после пилотных опытов записаны в
[протоколе](ipt_protocol_ru.md). Для запуска есть
[сценарий](../../scripts/science_ipt_study.sh).

| Вопрос | Первое чтение | Углублённая проверка |
|---|---|---|
| Где расходятся CPU и CUDA | [Численные ошибки](ipt_numerics_ru.md) | [По всей выборке](ipt_resolution_atlas_ru.md), [интегрирование по зоне](ipt_spatial_ru.md), [что делает η](ipt_eta_ru.md) |
| От чего зависит число нарушений | [Независимый пересчёт](ipt_compare_blind_ru.md) | [Рецензия по маскам и парной вероятности](ipt_map_referee_ru.md) |
| Какие результаты зависят от ветви | [Атлас продолжений](ipt_atlas_ru.md) | [Локальная схема](ipt_local_fold_ru.md), [предел по импульсам](ipt_hexagon_ru.md) |
| Есть ли физически невозможное точное решение IPT | [Уравнения, точные проверки](ipt_math_ru.md) | [Замкнутая решётка](ipt_coupled_ru.md), [соотношение Максвелла](ipt_secant_ru.md) |
| Исключена ли другая ветвь | [Контрпример для примеси](ipt_box_ru.md) | [Все корни примеси](ipt_global_ru.md), [изменение ванны](ipt_neighborhood_ru.md), [нейтральность](ipt_neutrality_ru.md) |
| Что можно проверить по конечным числам | [Границы распределения заряда](ipt_charge_ru.md) | [Проекции](ipt_projection_ru.md), [токи и 512 частот](ipt_current_ru.md) |
| Что теряет интерполяция между точными пределами | [Два узла](ipt_two_site_ru.md) | [Сателлиты](ipt_satellite_ru.md), [температура и обмен](ipt_crossover_ru.md), [узкая ванна](ipt_width_ru.md) |
| Видна ли ошибка в произвольной полосе | [Два хвоста](ipt_tails_ru.md) | [Отклик на один уровень](ipt_pole_ru.md), [переходы атома](ipt_mirror_ru.md) |
| Как заменить IPT | [Точная конечная система](exact_impurity_ru.md) | [Точная примесь в DMFT](ipt_exact_dmft_ru.md), [сжатие ванны с границей ошибки](ipt_compression_ru.md) |
| Что проверено на реальных образцах | [Rai, Wong и Zhang](ipt_observations_ru.md) | [Каналы STM](ipt_channels_ru.md), [температурная проверка](ipt_temperature_ru.md) |
| Какие численные изменения изменяют решение | [Сдвиги каскадов, ширин, параметров](ipt_impact_ru.md) | [Ветви](ipt_ridge_blind_ru.md), [контрпримеры](ipt_impact_referee_ru.md), [проекция STM](ipt_stm_predict_referee_ru.md) |
| Стоит ли заменять конкурсную библиотеку | [Причина смены ответов](ipt_probe_cause_ru.md), [открытые карты](ipt_probe_impact_ru.md) | [Все строки двух выпусков](ipt_global_row_ru.md), [чувствительность к сетке](ipt_row_referee_ru.md), [рецензия](ipt_probe_referee_ru.md) |
| Какие образцы можно сравнивать | [Идентификация чипов](ipt_sample_identity_ru.md) | [Прямой прогноз](../../scripts/science_ipt_stm_predict.py), [поправка на отклик зонда](../../scripts/science_ipt_tunnel_transfer.py) |
| Что даёт CT-QMC | [Оси и единицы](ipt_qmc_units_blind_ru.md) | [Независимые контрасты центра и крыльев](ipt_qmc_blind_ru.md), [критика контраста](ipt_qmc_critical_ru.md), [перенос веса](ipt_band_independent_ru.md) |
| Видно ли одно и то же на двух сканах одного чипа | [Отдельные участки Oh и Wong](ipt_oh_repeat_independent_ru.md) | [Критика гармоники и ступени](ipt_repeat_referee_ru.md), [проверка первоисточников](../../scripts/science_ipt_stm_original.py) |
| Есть ли единая поправка к положению перестроек | [Отслеживание пиков](ipt_pin_independent_ru.md) | [Измерения Wong и Oh](ipt_stm_events_blind_ru.md), [проверка границ плато](ipt_pin_critic_ru.md) |
| Меняются ли параметры на реальных картах | [Независимый подбор по переносу массы](ipt_blind_inverse_ru.md) | [Один и тот же банк при семи численных вариантах](../../scripts/science_ipt_sample_inverse.py) |
| Почему чувствителен второй каскад | [Разбор при 2,0](ipt_two_attribution_ru.md) | [Вычисление признаков](../../scripts/science_ipt_alarm_data.py), [перенос по углу и температуре](../../scripts/science_ipt_alarm.py) |
| Что даёт точная примесь около третьей перестройки | [Решения на мнимой оси](../../scripts/science_ipt_third_axis.py), [сопоставление](../../scripts/science_ipt_third_observe.py) | [Центральный вес](ipt_center_independent_ru.md), [проверка CT-HYB](ipt_ct_referee_ru.md) |
| Какие статические механизмы проверены | [Источники](ipt_static_sources_ru.md), [проверка минимума](ipt_static_minimum_blind_ru.md) | [Критика устойчивости](ipt_static_referee_ru.md), [дисперсия](ipt_dispersion_blind_ru.md) |
| Воспроизводятся ли позиции особенностей между приборами | [Wong и Oh](ipt_stm_events_blind_ru.md) | [Перенос веса и ширины](../../scripts/science_ipt_impact.py) |
| Объясняют ли нагрев независимые ячейки | [Кривизна](ipt_cell_blind_ru.md), [ограничения](ipt_cell_referee_ru.md) | [Неоднородность](ipt_spread_blind_ru.md), [два квартета](ipt_quartet_blind_ru.md), [источники статической модели](ipt_static_sources_ru.md) |
| Можно ли подогнать произвольную плотность состояний | [Одна температура](ipt_gate_blind_ru.md), [рецензия](ipt_gate_referee_ru.md) | [Перенос на другую температуру](ipt_common_dos_blind_ru.md), [проверка неизвестных краёв](ipt_bridge_referee_ru.md) |

Проверки по конечному числу частот относятся к указанным допускам на
функции, аналитические результаты — к явным предпосылкам теорем, данные
прибора — к конкретному образцу. Они отвечают на три разных вопроса.
Тексты записаны в репозитории. Тяжёлые массивы и оригинальные входы
остаются в каталоге расчёта, указанном в [состоянии](ipt_state_ru.md).
