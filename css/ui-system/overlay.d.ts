/* overlay.js 의 타입 — ui-system 에서 받은 사본. 손대지 않는다 */
export {};
declare global {
  var overlay: {
    /** 알림을 띄운다. 앞 알림을 바꾼다. wait 를 켜면 앞 알림이 사라진 뒤에 보인다. 돌려받은 함수를 부르면 거둔다 */
    toast(message: string, options?: { kind?: 'success' | 'warning' | 'danger'; action?: { label: string; run: () => void } | null; wait?: boolean }): () => void;
    /** 확인 창으로 묻는다. 바깥, Esc, 닫기는 false 다 */
    ask(options: { title: string; text?: string; yes?: string; no?: string; danger?: boolean }): Promise<boolean>;
    /** 쓰던 글이 있으면 묻고 닫는다. 닫았으면 true */
    close(dialog: HTMLDialogElement | null): Promise<boolean>;
  };
}
